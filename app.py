"""
PyClimaExplorer — TECHNEX '26 · IIT (BHU)
Features:
  • Demo / Upload data switcher
  • .nc (NetCDF) file upload with auto variable detection
  • Temperature / Precipitation / Wind Speed spatial maps
  • Dedicated Wind Map (U+V vectors, wind rose, time-series)
  • Year comparison mode · Story / guided-tour mode
"""

import io
import tempfile
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import xarray as xr

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PyClimaExplorer",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# THEME
# ─────────────────────────────────────────────────────────────────────────────
DARK_BG  = "#0b1120"
CARD_BG  = "#0f1c35"
BORDER   = "#1e3a5f"
FONT_COL = "#e2e8f0"
MUTED    = "#64748b"
ACCENT   = "#38bdf8"
ACCENT2  = "#f97316"
GREEN    = "#22c55e"
RED      = "#ef4444"
PURPLE   = "#a78bfa"

def dl(**extra):
    b = dict(paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
             font=dict(color=FONT_COL, family="DM Sans"))
    b.update(extra)
    return b

GEO_STYLE = dict(
    bgcolor="#080e1c",
    showland=True,        landcolor="#152035",
    showocean=True,       oceancolor="#08111e",
    showlakes=True,       lakecolor="#08111e",
    showcoastlines=True,  coastlinecolor="#2d4a6e",
    showcountries=True,   countrycolor=BORDER,
    showframe=False,
    projection_type="natural earth",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
    background-color: {DARK_BG}; color: {FONT_COL};
}}
.main {{ background-color: {DARK_BG}; padding-top: 0.5rem; }}
section[data-testid="stSidebar"] {{
    background-color: #090e1c;
    border-right: 1px solid {BORDER};
}}
h1,h2,h3 {{ font-family:'Space Mono',monospace; color:{ACCENT}; }}

.mc {{
    background: linear-gradient(135deg,{CARD_BG} 0%,#152240 100%);
    border:1px solid {BORDER}; border-radius:14px;
    padding:18px 14px; text-align:center;
    box-shadow:0 4px 24px rgba(56,189,248,.07);
    transition:transform .15s;
}}
.mc:hover {{ transform:translateY(-2px); }}
.mv {{ font-family:'Space Mono',monospace; font-size:1.85rem; font-weight:700; }}
.ml {{ font-size:.72rem; color:{MUTED}; letter-spacing:.1em; text-transform:uppercase; margin-top:4px; }}
.ms {{ font-size:.7rem; color:{MUTED}; }}

.sec-header {{
    font-family:'Space Mono',monospace; color:{ACCENT};
    font-size:.95rem; letter-spacing:.06em; text-transform:uppercase;
    border-left:3px solid {ACCENT}; padding-left:10px;
    margin:28px 0 10px 0;
}}

.badge {{
    display:inline-block; background:{BORDER}; color:{ACCENT};
    border-radius:6px; padding:2px 10px; font-size:.72rem;
    font-family:'Space Mono',monospace; margin-right:5px;
}}

/* data source switcher cards */
.ds-card {{
    background:{CARD_BG}; border:1px solid {BORDER}; border-radius:10px;
    padding:12px 14px; margin-bottom:8px; cursor:pointer;
    transition:border-color .15s, box-shadow .15s;
}}
.ds-card.active {{
    border-color:{ACCENT}; box-shadow:0 0 12px rgba(56,189,248,.18);
}}
.ds-title {{ font-family:'Space Mono',monospace; font-size:.82rem; color:{FONT_COL}; }}
.ds-desc  {{ font-size:.72rem; color:{MUTED}; margin-top:3px; }}

/* upload zone */
.upload-info {{
    background:{CARD_BG}; border:1px dashed {BORDER}; border-radius:10px;
    padding:14px 16px; font-size:.8rem; color:{MUTED}; line-height:1.8;
}}

/* dataset info table */
.info-table {{ width:100%; border-collapse:collapse; font-size:.8rem; }}
.info-table td {{ padding:5px 8px; border-bottom:1px solid {BORDER}; }}
.info-table td:first-child {{ color:{MUTED}; width:38%; }}
.info-table td:last-child  {{ color:{FONT_COL}; font-family:'Space Mono',monospace; font-size:.75rem; }}

.wl {{
    background:{CARD_BG}; border:1px solid {BORDER}; border-radius:10px;
    padding:12px 16px; font-size:.8rem; color:{MUTED}; line-height:1.9;
}}
hr {{ border-color:{BORDER}; margin:14px 0; }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS — NC FILE PARSING
# ─────────────────────────────────────────────────────────────────────────────
COORD_ALIASES = {
    "lat": ["lat", "latitude", "y", "nav_lat", "LAT", "Latitude"],
    "lon": ["lon", "longitude", "x", "nav_lon", "LON", "Longitude"],
    "time": ["time", "Time", "T", "DATE", "date"],
}

def _find_coord(ds, role):
    for alias in COORD_ALIASES[role]:
        if alias in ds.coords or alias in ds.dims:
            return alias
    return None

def _wind_vars(ds):
    """Try to detect u, v wind component names in an uploaded dataset."""
    u_names = ["u10","u","U","ua","uas","uwnd","eastward_wind","UGRD"]
    v_names = ["v10","v","V","va","vas","vwnd","northward_wind","VGRD"]
    u = next((n for n in u_names if n in ds), None)
    v = next((n for n in v_names if n in ds), None)
    return u, v

def load_nc_bytes(raw_bytes):
    """
    Load an uploaded NetCDF file (bytes) into an xarray Dataset.
    Normalises coordinate names to lat/lon/time.
    Returns (ds, error_string_or_None).
    """
    try:
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as f:
            f.write(raw_bytes)
            f.flush()
            ds = xr.open_dataset(f.name, engine="netcdf4")

        # Normalise coordinate names
        renames = {}
        for role in ["lat", "lon", "time"]:
            found = _find_coord(ds, role)
            if found and found != role:
                renames[found] = role
        if renames:
            ds = ds.rename(renames)

        return ds, None
    except Exception as e:
        return None, str(e)


def nc_to_standard_climate_ds(ds, var_name, units_hint=""):
    """
    Wraps a variable from an uploaded ds into the standard
    {"value": (lat,lon,time)} Dataset the rest of the app expects.
    """
    da = ds[var_name]
    # Drop extra dims (level, pressure, etc.) by selecting first index
    extra_dims = [d for d in da.dims if d not in ("lat","lon","time")]
    for dim in extra_dims:
        da = da.isel({dim: 0})
    # Ensure (lat, lon, time) order
    available = [d for d in ["lat","lon","time"] if d in da.dims]
    da = da.transpose(*available)

    units = units_hint or da.attrs.get("units", "")
    # Pick a sensible colorscale by variable name / units
    vl = var_name.lower()
    if any(k in vl for k in ["temp","t2m","tas","tmp","°c","kelvin"]):
        cscale = "RdBu_r"
    elif any(k in vl for k in ["precip","rain","pr","tp"]):
        cscale = "YlGnBu"
    elif any(k in vl for k in ["wind","speed","ws","sfcwind"]):
        cscale = "Plasma"
    elif any(k in vl for k in ["humid","rh","q"]):
        cscale = "Teal"
    else:
        cscale = "Viridis"

    return xr.Dataset(
        {"value": da},
        attrs={"units": units, "colorscale": cscale},
    )


def nc_to_standard_wind_ds(ds, u_name, v_name):
    """Build a wind Dataset (u10, v10, speed) from uploaded file."""
    u = ds[u_name]
    v = ds[v_name]
    for dim in [d for d in u.dims if d not in ("lat","lon","time")]:
        u = u.isel({dim: 0})
        v = v.isel({dim: 0})
    avail = [d for d in ["lat","lon","time"] if d in u.dims]
    u = u.transpose(*avail)
    v = v.transpose(*avail)
    speed = np.sqrt(u**2 + v**2)
    return xr.Dataset(
        {"u10": u, "v10": v, "speed": speed},
        coords=u.coords,
        attrs={"units": "m/s"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# DEMO DATA GENERATORS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def generate_climate_ds(variable, start_year, end_year):
    lats  = np.linspace(-90, 90, 73)
    lons  = np.linspace(-180, 180, 144)
    dates = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="MS")
    rng   = np.random.default_rng(42)
    n_t   = len(dates)

    if variable == "Temperature (°C)":
        base = 15 - np.abs(lats[:, None]) * 0.5
        seas = np.sin(np.linspace(0, 2*np.pi*n_t, n_t)) * 6
        data = base[..., np.newaxis] + seas[np.newaxis, np.newaxis, :] + rng.normal(0, 1.2, (len(lats), len(lons), n_t))
        units, cscale = "°C", "RdBu_r"
    elif variable == "Precipitation (mm/day)":
        base = np.clip(3 - np.abs(lats[:, None]) * 0.04, 0.1, 12)
        data = base[..., np.newaxis] * np.abs(rng.normal(1, 0.6, (len(lats), len(lons), n_t)))
        units, cscale = "mm/day", "YlGnBu"
    else:
        base = 5 + np.abs(lats[:, None]) * 0.12
        data = np.clip(base[..., np.newaxis] + rng.normal(0, 2.5, (len(lats), len(lons), n_t)), 0, None)
        units, cscale = "m/s", "Plasma"

    return xr.Dataset(
        {"value": (["lat","lon","time"], data)},
        coords={"lat": lats, "lon": lons, "time": dates},
        attrs={"units": units, "colorscale": cscale},
    )

@st.cache_data
def generate_wind_ds(start_year, end_year):
    lats  = np.linspace(-90, 90, 37)
    lons  = np.linspace(-180, 180, 72)
    dates = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="MS")
    rng   = np.random.default_rng(7)
    n_t   = len(dates)

    u_bg = np.array([
        -6*np.cos(np.radians(lat*3)) if abs(lat)<30
        else (9*np.sin(np.radians((abs(lat)-30)*3)) if abs(lat)<60 else -4)
        for lat in lats
    ])
    v_bg = np.array([-3*np.sin(np.radians(lat*2)) for lat in lats])
    u_base = np.tile(u_bg[:, None], (1, len(lons)))
    v_base = np.tile(v_bg[:, None], (1, len(lons)))

    lw_u = 2.5*np.sin(np.radians(lons*2))[None, :]
    lw_v = 2.0*np.cos(np.radians(lons*2))[None, :]
    months   = np.array([pd.Timestamp(t).month for t in dates])
    season_u = 3*np.sin(2*np.pi*(months-1)/12)
    season_v = 2*np.cos(2*np.pi*(months-1)/12)

    u = (u_base+lw_u)[..., None] + season_u[None,None,:] + rng.normal(0,1.5,(len(lats),len(lons),n_t))
    v = (v_base+lw_v)[..., None] + season_v[None,None,:] + rng.normal(0,1.2,(len(lats),len(lons),n_t))
    spd = np.sqrt(u**2 + v**2)

    return xr.Dataset(
        {"u10":(["lat","lon","time"],u), "v10":(["lat","lon","time"],v), "speed":(["lat","lon","time"],spd)},
        coords={"lat":lats,"lon":lons,"time":dates},
        attrs={"units":"m/s"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# PLOT BUILDERS
# ─────────────────────────────────────────────────────────────────────────────
def build_wind_map(wds, time_idx, arrow_scale=0.6):
    t    = min(time_idx, len(wds.time)-1)
    u2d  = wds["u10"].isel(time=t).values
    v2d  = wds["v10"].isel(time=t).values
    sp2d = wds["speed"].isel(time=t).values
    tstr = str(wds.time.values[t])[:10]
    lats, lons = wds.lat.values, wds.lon.values

    step = 2
    ls, ms_ = lats[::step], lons[::step]
    u_s, v_s, sp_s = u2d[::step,::step], v2d[::step,::step], sp2d[::step,::step]
    lg, mg = np.meshgrid(ms_, ls)
    fl, flo, fu, fv, fsp = mg.flatten(), lg.flatten(), u_s.flatten(), v_s.flatten(), sp_s.flatten()

    max_sp = np.percentile(fsp, 98) or 1.0
    scale  = arrow_scale * (fsp/max_sp)
    tip_lat = fl  + fv/(fsp+1e-6)*scale*2.0
    tip_lon = flo + fu/(fsp+1e-6)*scale*3.0

    seg_lat, seg_lon = [], []
    for a,b_,c,d in zip(fl, flo, tip_lat, tip_lon):
        seg_lat += [a, c, None]; seg_lon += [b_, d, None]

    lgg, mgg = np.meshgrid(lons, lats)
    bg = pd.DataFrame({"lat":mgg.flatten()[::2],"lon":lgg.flatten()[::2],"speed":sp2d.flatten()[::2]})

    fig = go.Figure()
    fig.add_trace(go.Scattergeo(lat=bg["lat"],lon=bg["lon"],mode="markers",
        marker=dict(size=4,color=bg["speed"],colorscale="Plasma",cmin=0,cmax=float(sp2d.max()),
                    showscale=True,opacity=0.7,
                    colorbar=dict(title=dict(text="m/s",font=dict(color=FONT_COL,size=11)),
                                  tickfont=dict(color=FONT_COL,size=10),bgcolor=CARD_BG,
                                  outlinecolor=BORDER,len=0.65,x=1.01)),
        hovertemplate="Lat %{lat:.1f}° Lon %{lon:.1f}°<br>Speed: %{marker.color:.1f} m/s<extra></extra>",
        name="Wind Speed"))
    fig.add_trace(go.Scattergeo(lat=seg_lat,lon=seg_lon,mode="lines",
        line=dict(color="rgba(255,255,255,0.5)",width=1.2),hoverinfo="skip",name="Direction"))
    fig.add_trace(go.Scattergeo(lat=tip_lat,lon=tip_lon,mode="markers",
        marker=dict(size=3.5,color=fsp,colorscale="Plasma",cmin=0,cmax=float(sp2d.max()),showscale=False),
        hovertemplate="Lat %{lat:.1f}° Lon %{lon:.1f}°<br>%{marker.color:.1f} m/s<extra></extra>",
        showlegend=False))
    fig.update_layout(**dl(
        title=dict(text=f"🌬️ Global Wind Field  ·  {tstr}",font=dict(color=ACCENT,size=14,family="Space Mono")),
        height=520, margin=dict(l=0,r=0,t=50,b=0),
        legend=dict(bgcolor=CARD_BG,bordercolor=BORDER,font=dict(color=FONT_COL),x=0.01,y=0.01),
    ), geo=GEO_STYLE)
    return fig, tstr


def build_wind_rose(wds, sel_lat, sel_lon, n_bins=16):
    li = int(np.argmin(np.abs(wds.lat.values - sel_lat)))
    lo = int(np.argmin(np.abs(wds.lon.values - sel_lon)))
    u_ts = wds["u10"].isel(lat=li,lon=lo).values
    v_ts = wds["v10"].isel(lat=li,lon=lo).values
    sp_ts= wds["speed"].isel(lat=li,lon=lo).values
    direction = (np.degrees(np.arctan2(-u_ts,-v_ts))+360)%360

    edges  = np.linspace(0,360,n_bins+1)
    centers= (edges[:-1]+edges[1:])/2
    freq   = np.zeros(n_bins); msp = np.zeros(n_bins)
    for i in range(n_bins):
        m = (direction>=edges[i])&(direction<edges[i+1])
        freq[i] = m.sum(); msp[i] = sp_ts[m].mean() if m.sum() else 0

    compass = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"][:n_bins]
    fig = go.Figure(go.Barpolar(r=freq, theta=centers, width=360/n_bins*0.9,
        marker=dict(color=msp, colorscale="Plasma", cmin=0, cmax=float(sp_ts.max()),
                    showscale=True, opacity=0.85, line=dict(color=DARK_BG,width=0.5),
                    colorbar=dict(title=dict(text="Mean Speed (m/s)",font=dict(color=FONT_COL,size=10)),
                                  tickfont=dict(color=FONT_COL,size=9),bgcolor=CARD_BG,outlinecolor=BORDER,len=0.6)),
        hovertemplate="Dir: %{theta:.0f}°<br>Freq: %{r} steps<br>Mean: %{marker.color:.1f} m/s<extra></extra>",text=compass))
    fig.update_layout(**dl(
        title=dict(text=f"🌹 Wind Rose  ({sel_lat:.1f}°N, {sel_lon:.1f}°E)",
                   font=dict(color=ACCENT,size=13,family="Space Mono")),
        height=400, margin=dict(l=40,r=60,t=55,b=40),
    ), polar=dict(bgcolor=CARD_BG,
        angularaxis=dict(tickfont=dict(color=FONT_COL,size=10),direction="clockwise",rotation=90,
                         tickvals=list(range(0,360,22)),ticktext=compass,gridcolor=BORDER,linecolor=BORDER),
        radialaxis=dict(tickfont=dict(color=MUTED,size=9),gridcolor=BORDER,linecolor=BORDER,ticksuffix=" mo")))
    return fig


def build_wind_timeseries(wds, sel_lat, sel_lon):
    li = int(np.argmin(np.abs(wds.lat.values - sel_lat)))
    lo = int(np.argmin(np.abs(wds.lon.values - sel_lon)))
    u_ts  = wds["u10"].isel(lat=li,lon=lo).to_series()
    v_ts  = wds["v10"].isel(lat=li,lon=lo).to_series()
    sp_ts = wds["speed"].isel(lat=li,lon=lo).to_series()

    fig = make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=0.08,
                        subplot_titles=["Wind Speed (m/s)","U / V Components (m/s)"])
    fig.add_trace(go.Scatter(x=sp_ts.index,y=sp_ts.values,mode="lines",
        line=dict(color=ACCENT,width=1.8),fill="tozeroy",fillcolor="rgba(56,189,248,0.08)",
        name="Speed",hovertemplate="%{x|%b %Y}<br>Speed: %{y:.1f} m/s<extra></extra>"),row=1,col=1)
    fig.add_trace(go.Scatter(x=sp_ts.rolling(12,center=True).mean().index,
        y=sp_ts.rolling(12,center=True).mean().values,mode="lines",
        line=dict(color=ACCENT2,width=2,dash="dash"),name="12-mo mean"),row=1,col=1)
    fig.add_trace(go.Scatter(x=u_ts.index,y=u_ts.values,mode="lines",
        line=dict(color=PURPLE,width=1.4),name="U (zonal)",opacity=0.85),row=2,col=1)
    fig.add_trace(go.Scatter(x=v_ts.index,y=v_ts.values,mode="lines",
        line=dict(color="#34d399",width=1.4),name="V (meridional)",opacity=0.85),row=2,col=1)
    fig.add_hline(y=0,line=dict(color=MUTED,width=1,dash="dot"),row=2,col=1)
    fig.update_layout(**dl(
        title=dict(text=f"Wind Time-Series  ({sel_lat:.1f}°N, {sel_lon:.1f}°E)",
                   font=dict(color=ACCENT,size=13,family="Space Mono")),
        height=420, margin=dict(l=50,r=30,t=55,b=40),
        legend=dict(bgcolor=CARD_BG,bordercolor=BORDER,font=dict(color=FONT_COL)),
        hovermode="x unified",
    ))
    for r in [1,2]:
        fig.update_xaxes(gridcolor=BORDER,zerolinecolor=BORDER,row=r,col=1)
        fig.update_yaxes(gridcolor=BORDER,zerolinecolor=BORDER,row=r,col=1)
    for ann in fig.layout.annotations:
        ann.font.color = MUTED; ann.font.size = 11
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
hc1, hc2 = st.columns([1, 8])
with hc1:
    st.markdown("<div style='font-size:2.8rem;padding-top:6px'>🌍</div>", unsafe_allow_html=True)
with hc2:
    st.markdown(f"""
    <h1 style='margin-bottom:2px'>PyClimaExplorer</h1>
    <p style='color:{MUTED};margin:0;font-size:.88rem'>
        Interactive Climate &amp; Wind Visualization Dashboard &nbsp;
        <span class='badge'>TECHNEX '26</span>
        <span class='badge'>ERA5-compatible</span>
        <span class='badge'>NetCDF Upload</span>
    </p>""", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"<div style='font-family:Space Mono;color:{ACCENT};font-size:.85rem;letter-spacing:.06em'>⚙ CONTROLS</div>", unsafe_allow_html=True)

    # ══ DATA SOURCE SWITCHER ══════════════════════════════════════════════════
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(f"<div style='color:{MUTED};font-size:.78rem;text-transform:uppercase;letter-spacing:.07em'>📂 Data Source</div>", unsafe_allow_html=True)

    data_source = st.radio(
        "data_source",
        ["🧪 Demo Data", "📁 Upload NetCDF"],
        label_visibility="collapsed",
        key="data_source_radio",
    )

    uploaded_nc   = None
    uploaded_ds   = None   # raw xr.Dataset from file
    upload_error  = None
    nc_var_names  = []
    nc_wind_u     = None
    nc_wind_v     = None

    if data_source == "📁 Upload NetCDF":
        st.markdown(f"""
        <div class='upload-info'>
          Supported formats: <b>NetCDF3 / NetCDF4</b> (.nc)<br>
          Expected coords: <code>lat</code>, <code>lon</code>, <code>time</code><br>
          For wind map: variables <code>u10</code>/<code>v10</code> or similar<br>
          Free datasets: <a href='https://cds.climate.copernicus.eu' target='_blank' style='color:{ACCENT}'>ERA5 (Copernicus)</a> ·
          <a href='https://earthdata.nasa.gov' target='_blank' style='color:{ACCENT}'>NASA EARTHDATA</a>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        uploaded_nc = st.file_uploader(
            "Drop your .nc file here",
            type=["nc"],
            key="nc_uploader",
            help="NetCDF3 or NetCDF4 files with lat/lon/time coordinates",
        )

        if uploaded_nc is not None:
            with st.spinner("Parsing NetCDF file…"):
                raw = uploaded_nc.read()
                uploaded_ds, upload_error = load_nc_bytes(raw)

            if upload_error:
                st.error(f"❌ Could not parse file:\n{upload_error}")
                data_source = "🧪 Demo Data"   # graceful fallback
            else:
                # List data variables (skip pure coordinate vars)
                nc_var_names = [v for v in uploaded_ds.data_vars]
                nc_wind_u, nc_wind_v = _wind_vars(uploaded_ds)
                st.success(f"✅ Loaded **{uploaded_nc.name}**")

                # Show dataset info
                lat_c = uploaded_ds.coords.get("lat")
                lon_c = uploaded_ds.coords.get("lon")
                tim_c = uploaded_ds.coords.get("time")
                st.markdown(f"""
                <table class='info-table'>
                  <tr><td>Variables</td><td>{", ".join(nc_var_names)}</td></tr>
                  <tr><td>Lat range</td><td>{float(lat_c.min()):.1f}° → {float(lat_c.max()):.1f}°</td></tr>
                  <tr><td>Lon range</td><td>{float(lon_c.min()):.1f}° → {float(lon_c.max()):.1f}°</td></tr>
                  <tr><td>Time steps</td><td>{len(tim_c)}</td></tr>
                  <tr><td>Time range</td><td>{str(tim_c.values[0])[:10]} → {str(tim_c.values[-1])[:10]}</td></tr>
                  <tr><td>Wind vars</td><td>U={nc_wind_u or "—"}  V={nc_wind_v or "—"}</td></tr>
                </table>
                """, unsafe_allow_html=True)
        else:
            st.info("⬆️ Upload a .nc file to use real data.")

    # ══ VIEW SWITCHER ═════════════════════════════════════════════════════════
    st.markdown("<hr>", unsafe_allow_html=True)
    active_tab = st.radio("View", ["🌡 Climate Variables", "🌬 Wind Map"], label_visibility="collapsed")

    # ══ DEMO-ONLY YEAR RANGE ══════════════════════════════════════════════════
    if data_source == "🧪 Demo Data":
        st.markdown("<hr>", unsafe_allow_html=True)
        year_range = st.slider("Year Range (Demo)", 1990, 2024, (2012, 2022))
    else:
        year_range = (2012, 2022)  # placeholder; not used for uploaded data

    # ══ LOCATION PIN ══════════════════════════════════════════════════════════
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(f"<div style='color:{MUTED};font-size:.78rem;text-transform:uppercase;letter-spacing:.07em'>📍 Location Pin</div>", unsafe_allow_html=True)
    sel_lat = st.slider("Latitude",  -90.0,  90.0,  20.8, step=2.5)
    sel_lon = st.slider("Longitude", -180.0, 180.0, 78.9, step=2.5)

    # ══ TIME SLICE ════════════════════════════════════════════════════════════
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(f"<div style='color:{MUTED};font-size:.78rem;text-transform:uppercase;letter-spacing:.07em'>🗓 Time Slice</div>", unsafe_allow_html=True)

    # Determine max time steps from actual data if uploaded
    if data_source == "📁 Upload NetCDF" and uploaded_ds is not None:
        _n_times = len(uploaded_ds.coords.get("time", [1]))
    else:
        _n_times = max(1, (year_range[1] - year_range[0]) * 12)

    time_index = st.slider("Month / Step Index", 0, max(0, _n_times - 1), 0)

    # ══ CLIMATE VAR OPTIONS ═══════════════════════════════════════════════════
    if active_tab == "🌡 Climate Variables":
        st.markdown("<hr>", unsafe_allow_html=True)
        if data_source == "🧪 Demo Data":
            variable = st.selectbox("Variable", ["Temperature (°C)", "Precipitation (mm/day)", "Wind Speed (m/s)"])
        else:
            if nc_var_names:
                variable = st.selectbox("Variable (from file)", nc_var_names)
                units_hint = st.text_input("Units hint (optional)", placeholder="e.g. °C, mm/day, m/s")
            else:
                variable = None
                units_hint = ""

        compare_mode = st.toggle("🆚 Year Comparison", value=False)
        if compare_mode and data_source == "🧪 Demo Data":
            yrs    = list(range(year_range[0], year_range[1]+1))
            year_a = st.selectbox("Year A", yrs, index=0)
            year_b = st.selectbox("Year B", yrs, index=min(5, len(yrs)-1))
        elif compare_mode:
            st.caption("Year comparison only available in Demo mode.")
            compare_mode = False

        story_mode = st.toggle("🗺 Story Mode", value=False)

    # ══ WIND MAP OPTIONS ══════════════════════════════════════════════════════
    if active_tab == "🌬 Wind Map":
        st.markdown("<hr>", unsafe_allow_html=True)
        arrow_scale = st.slider("Arrow Scale", 0.2, 1.5, 0.6, step=0.1)
        show_rose   = st.toggle("Show Wind Rose", value=True)
        show_wts    = st.toggle("Show Wind Time-Series", value=True)

        if data_source == "📁 Upload NetCDF" and uploaded_ds is not None:
            all_vars = list(uploaded_ds.data_vars)
            default_u = all_vars.index(nc_wind_u) if nc_wind_u in all_vars else 0
            default_v = all_vars.index(nc_wind_v) if nc_wind_v in all_vars else min(1, len(all_vars)-1)
            nc_wind_u = st.selectbox("U (zonal) variable", all_vars, index=default_u)
            nc_wind_v = st.selectbox("V (meridional) variable", all_vars, index=default_v)


# ─────────────────────────────────────────────────────────────────────────────
# RESOLVE DATASETS based on data_source
# ─────────────────────────────────────────────────────────────────────────────
using_upload = (data_source == "📁 Upload NetCDF" and uploaded_ds is not None)

if active_tab == "🌡 Climate Variables":
    if using_upload:
        if variable:
            try:
                ds = nc_to_standard_climate_ds(uploaded_ds, variable, units_hint)
                units      = ds.attrs["units"] or variable
                colorscale = ds.attrs["colorscale"]
            except Exception as e:
                st.error(f"Failed to load variable '{variable}': {e}")
                st.stop()
        else:
            st.warning("No variables found in uploaded file.")
            st.stop()
    else:
        ds         = generate_climate_ds(variable, year_range[0], year_range[1])
        units      = ds.attrs["units"]
        colorscale = ds.attrs["colorscale"]

if active_tab == "🌬 Wind Map":
    if using_upload:
        if nc_wind_u and nc_wind_v and nc_wind_u in uploaded_ds and nc_wind_v in uploaded_ds:
            try:
                wds = nc_to_standard_wind_ds(uploaded_ds, nc_wind_u, nc_wind_v)
            except Exception as e:
                st.error(f"Failed to build wind dataset: {e}")
                st.stop()
        else:
            st.warning("⚠️ Wind variables (U/V) not found in uploaded file. Showing demo wind data instead.")
            wds = generate_wind_ds(year_range[0], year_range[1])
    else:
        wds = generate_wind_ds(year_range[0], year_range[1])


# ─────────────────────────────────────────────────────────────────────────────
# DATA SOURCE BANNER
# ─────────────────────────────────────────────────────────────────────────────
if using_upload:
    st.markdown(f"""
    <div style='background:linear-gradient(90deg,#0f2a1e,#0f1c35);border:1px solid #22c55e;
    border-radius:10px;padding:10px 16px;font-size:.82rem;margin-bottom:12px;display:flex;align-items:center;gap:10px'>
      <span style='font-size:1.2rem'>📁</span>
      <span>Using uploaded file: <b style='color:{GREEN}'>{uploaded_nc.name}</b>
      &nbsp;·&nbsp; <span style='color:{MUTED}'>Switch to Demo Data in the sidebar to use synthetic data</span></span>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div style='background:linear-gradient(90deg,#0f1c35,#0b1120);border:1px solid {BORDER};
    border-radius:10px;padding:10px 16px;font-size:.82rem;margin-bottom:12px;display:flex;align-items:center;gap:10px'>
      <span style='font-size:1.2rem'>🧪</span>
      <span>Using <b style='color:{ACCENT}'>Demo Data</b> (physics-based synthetic) &nbsp;·&nbsp;
      <span style='color:{MUTED}'>Upload a real .nc file via "📁 Upload NetCDF" in the sidebar</span></span>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ══════════════  CLIMATE VARIABLES TAB  ═════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
if active_tab == "🌡 Climate Variables":

    # Clamp time index to dataset length
    t_idx = min(time_index, len(ds["value"].time)-1)

    # ── Metrics ───────────────────────────────────────────────────────────────
    gm   = float(ds["value"].mean())
    gmax = float(ds["value"].max())
    gmin = float(ds["value"].min())
    _ts  = ds["value"].mean(dim=[d for d in ["lat","lon"] if d in ds["value"].dims])
    tr   = float(_ts.values[-1] - _ts.values[0]) if len(_ts) > 1 else 0.0

    m1,m2,m3,m4 = st.columns(4)
    for col, label, val, suf in [
        (m1,"GLOBAL MEAN",gm,  units),
        (m2,"MAX",        gmax,units),
        (m3,"MIN",        gmin,units),
        (m4,"TREND Δ",    tr,  units),
    ]:
        with col:
            clr  = ACCENT if "TREND" not in label else (RED if tr>0 else GREEN)
            fval = f"{val:+.2f}" if "TREND" in label else f"{val:.2f}"
            st.markdown(f"""
            <div class='mc'>
              <div class='mv' style='color:{clr}'>{fval}</div>
              <div class='ms'>{suf}</div>
              <div class='ml'>{label}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Story Mode ────────────────────────────────────────────────────────────
    if story_mode:
        st.markdown("<div class='sec-header'>🗺 Guided Climate Tour</div>", unsafe_allow_html=True)
        for ttl, desc in [
            ("🌡️ El Niño Event",          "Warming anomaly in tropical Pacific — SSTs well above average."),
            ("🌧️ Monsoon Anomaly",         "Precipitation spike over South Asia; ~30% above climatological mean."),
            ("🌪️ Polar Vortex Disruption", "Unusual wind patterns at high latitudes — stratospheric warming event."),
        ]:
            st.info(f"**{ttl}** — {desc}")

    # ── Spatial Map ───────────────────────────────────────────────────────────
    st.markdown("<div class='sec-header'>🗺 Spatial Distribution Map</div>", unsafe_allow_html=True)

    slice_data = ds["value"].isel(time=t_idx).values
    slice_time = str(ds["value"].time.values[t_idx])[:10]

    lats_g, lons_g = np.meshgrid(ds["value"].lat.values, ds["value"].lon.values, indexing="ij")
    map_df = pd.DataFrame({
        "lat":   lats_g.flatten()[::3],
        "lon":   lons_g.flatten()[::3],
        "value": slice_data.flatten()[::3],
    })

    fig_map = go.Figure()
    fig_map.add_trace(go.Scattergeo(lat=map_df["lat"],lon=map_df["lon"],mode="markers",
        marker=dict(size=3,color=map_df["value"],colorscale=colorscale,showscale=True,opacity=0.88,
                    colorbar=dict(title=dict(text=units,font=dict(color=FONT_COL)),
                                  tickfont=dict(color=FONT_COL),bgcolor=CARD_BG,outlinecolor=BORDER,len=0.7)),
        hovertemplate="Lat %{lat:.1f}° Lon %{lon:.1f}°<br>%{marker.color:.2f} "+units+"<extra></extra>",
        name=variable if not using_upload else variable))
    fig_map.add_trace(go.Scattergeo(lat=[sel_lat],lon=[sel_lon],mode="markers",
        marker=dict(size=13,color=ACCENT2,symbol="circle",line=dict(width=2,color="white")),
        name="Selected Location",
        hovertemplate=f"📍 ({sel_lat:.1f}°, {sel_lon:.1f}°)<extra></extra>"))
    fig_map.update_layout(**dl(
        title=dict(text=f"{variable}  ·  {slice_time}",font=dict(color=ACCENT,size=13,family="Space Mono")),
        height=480,margin=dict(l=0,r=0,t=50,b=0),
        legend=dict(bgcolor=CARD_BG,bordercolor=BORDER,font=dict(color=FONT_COL)),
    ), geo=GEO_STYLE)
    st.plotly_chart(fig_map, use_container_width=True)

    # ── Time-Series ───────────────────────────────────────────────────────────
    st.markdown("<div class='sec-header'>📈 Time-Series at Selected Location</div>", unsafe_allow_html=True)

    lat_i = int(np.argmin(np.abs(ds["value"].lat.values - sel_lat)))
    lon_i = int(np.argmin(np.abs(ds["value"].lon.values - sel_lon)))
    ts_   = ds["value"].isel(lat=lat_i, lon=lon_i).to_series()
    roll_ = ts_.rolling(12, center=True).mean()

    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(x=ts_.index,y=ts_.values,mode="lines",
        line=dict(color=ACCENT,width=1.8),fill="tozeroy",fillcolor="rgba(56,189,248,0.07)",
        name=variable,hovertemplate="%{x|%b %Y}<br>%{y:.2f} "+units+"<extra></extra>"))
    fig_ts.add_trace(go.Scatter(x=roll_.index,y=roll_.values,mode="lines",
        line=dict(color=ACCENT2,width=2,dash="dash"),name="12-mo rolling mean"))
    fig_ts.update_layout(**dl(
        title=dict(text=f"{variable} @ ({sel_lat:.1f}°N, {sel_lon:.1f}°E)",
                   font=dict(color=ACCENT,size=13,family="Space Mono")),
        height=340,margin=dict(l=50,r=30,t=50,b=40),
        legend=dict(bgcolor=CARD_BG,bordercolor=BORDER),hovermode="x unified",
    ), xaxis=dict(title="Date",gridcolor=BORDER,zerolinecolor=BORDER),
       yaxis=dict(title=units,gridcolor=BORDER,zerolinecolor=BORDER))
    st.plotly_chart(fig_ts, use_container_width=True)

    # ── Year Comparison (Demo only) ───────────────────────────────────────────
    if compare_mode:
        st.markdown(f"<div class='sec-header'>🆚 {year_a} vs {year_b}</div>", unsafe_allow_html=True)
        ca, cb = st.columns(2)
        vmin_, vmax_ = float(ds["value"].min()), float(ds["value"].max())
        for col, yr in [(ca, year_a), (cb, year_b)]:
            yd   = ds["value"].sel(time=str(yr),method=None).mean(dim="time").values
            lg2, mg2 = np.meshgrid(ds["value"].lon.values, ds["value"].lat.values)
            cdf  = pd.DataFrame({"lat":mg2.flatten()[::3],"lon":lg2.flatten()[::3],"value":yd.flatten()[::3]})
            fc   = go.Figure(go.Scattergeo(lat=cdf["lat"],lon=cdf["lon"],mode="markers",
                marker=dict(size=3,color=cdf["value"],colorscale=colorscale,cmin=vmin_,cmax=vmax_,
                            showscale=True,
                            colorbar=dict(title=dict(text=units,font=dict(color=FONT_COL)),
                                          tickfont=dict(color=FONT_COL),bgcolor=CARD_BG)),
                hovertemplate="%{lat:.1f}° %{lon:.1f}°<br>%{marker.color:.2f} "+units+"<extra></extra>"))
            fc.update_layout(**dl(
                title=dict(text=f"{yr} Annual Mean",font=dict(color=ACCENT,size=12)),
                height=340,margin=dict(l=0,r=0,t=40,b=0),
            ), geo=GEO_STYLE)
            with col:
                st.plotly_chart(fc, use_container_width=True)

    # ── Histogram ─────────────────────────────────────────────────────────────
    st.markdown("<div class='sec-header'>📊 Value Distribution</div>", unsafe_allow_html=True)
    flat_  = ds["value"].values.flatten()
    sample_= flat_[~np.isnan(flat_)][::50]
    fig_h  = go.Figure(go.Histogram(x=sample_,nbinsx=60,marker_color=ACCENT,opacity=0.8,
        hovertemplate="Range: %{x}<br>Count: %{y}<extra></extra>"))
    fig_h.update_layout(**dl(
        title=dict(text=f"Distribution — {variable}",font=dict(color=ACCENT,size=13)),
        height=270,margin=dict(l=50,r=30,t=45,b=40),bargap=0.04,
    ), xaxis=dict(title=units,gridcolor=BORDER,zerolinecolor=BORDER),
       yaxis=dict(title="Count",gridcolor=BORDER,zerolinecolor=BORDER))
    st.plotly_chart(fig_h, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# ══════════════  WIND MAP TAB  ══════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
else:
    t_idx  = min(time_index, len(wds.time)-1)
    sp_sl  = wds["speed"].isel(time=t_idx).values
    u_sl   = wds["u10"].isel(time=t_idx).values
    v_sl   = wds["v10"].isel(time=t_idx).values

    li_w   = int(np.argmin(np.abs(wds.lat.values - sel_lat)))
    lo_w   = int(np.argmin(np.abs(wds.lon.values - sel_lon)))
    loc_sp = float(wds["speed"].isel(lat=li_w,lon=lo_w,time=t_idx))
    loc_u  = float(wds["u10"].isel(lat=li_w,lon=lo_w,time=t_idx))
    loc_v  = float(wds["v10"].isel(lat=li_w,lon=lo_w,time=t_idx))
    loc_dir= (np.degrees(np.arctan2(-loc_u,-loc_v))+360)%360
    cpts   = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"]
    c_lbl  = cpts[int((loc_dir+11.25)%360//22.5)]

    # Metrics
    wm1,wm2,wm3,wm4 = st.columns(4)
    for col,lbl,val,suf,clr in [
        (wm1,"GLOBAL MEAN",float(sp_sl.mean()),"m/s",ACCENT),
        (wm2,"MAX GUST",   float(sp_sl.max()), "m/s",RED),
        (wm3,"LOCAL SPEED",loc_sp,              "m/s",ACCENT2),
        (wm4,"LOCAL DIR",  loc_dir,             f"° ({c_lbl})",PURPLE),
    ]:
        with col:
            st.markdown(f"""
            <div class='mc'>
              <div class='mv' style='color:{clr}'>{val:.1f}</div>
              <div class='ms'>{suf}</div>
              <div class='ml'>{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Legend
    st.markdown(f"""
    <div class='wl'>
      <b style='color:{FONT_COL}'>How to read this map</b><br>
      🎨 <b>Colour</b> — wind speed (Plasma: dark=calm, bright=fast)<br>
      ➡️ <b>Arrows</b> — direction of flow; length ∝ speed<br>
      🟠 <b>Pin</b> — selected location ({sel_lat:.1f}°N, {sel_lon:.1f}°E) &nbsp;|&nbsp; Speed {loc_sp:.1f} m/s, Dir {loc_dir:.0f}° {c_lbl}<br>
      📐 <b>U</b> = zonal (W→E) &nbsp; <b>V</b> = meridional (S→N)
    </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # Global wind map
    st.markdown("<div class='sec-header'>🌬 Global Wind Field</div>", unsafe_allow_html=True)
    fig_wind, ts_lbl = build_wind_map(wds, t_idx, arrow_scale)
    fig_wind.add_trace(go.Scattergeo(lat=[sel_lat],lon=[sel_lon],mode="markers",
        marker=dict(size=13,color=ACCENT2,symbol="circle",line=dict(width=2,color="white")),
        name="Selected Location",
        hovertemplate=f"📍 ({sel_lat:.1f}°, {sel_lon:.1f}°)<br>Speed: {loc_sp:.1f} m/s, Dir: {loc_dir:.0f}° {c_lbl}<extra></extra>"))
    st.plotly_chart(fig_wind, use_container_width=True)

    # U/V component maps
    st.markdown("<div class='sec-header'>🧭 U / V Component Maps</div>", unsafe_allow_html=True)
    cu, cv = st.columns(2)
    lg_w, mg_w = np.meshgrid(wds.lon.values, wds.lat.values)
    for col, comp, name_, cs, ct in [
        (cu, u_sl, "U (Zonal)",      "RdBu_r", "U (m/s)"),
        (cv, v_sl, "V (Meridional)", "RdBu",   "V (m/s)"),
    ]:
        cdf2 = pd.DataFrame({"lat":mg_w.flatten()[::2],"lon":lg_w.flatten()[::2],"val":comp.flatten()[::2]})
        clim = float(np.abs(comp).max())
        fc2  = go.Figure(go.Scattergeo(lat=cdf2["lat"],lon=cdf2["lon"],mode="markers",
            marker=dict(size=4,color=cdf2["val"],colorscale=cs,cmin=-clim,cmax=clim,showscale=True,opacity=0.85,
                        colorbar=dict(title=dict(text=ct,font=dict(color=FONT_COL)),
                                      tickfont=dict(color=FONT_COL),bgcolor=CARD_BG,outlinecolor=BORDER,len=0.65)),
            hovertemplate=f"Lat %{{lat:.1f}}° Lon %{{lon:.1f}}°<br>{name_}: %{{marker.color:.1f}} m/s<extra></extra>"))
        fc2.update_layout(**dl(
            title=dict(text=f"{name_}  ·  {ts_lbl}",font=dict(color=ACCENT,size=12)),
            height=360,margin=dict(l=0,r=0,t=45,b=0),
        ), geo=GEO_STYLE)
        with col: st.plotly_chart(fc2, use_container_width=True)

    # Wind Rose
    if show_rose:
        st.markdown("<div class='sec-header'>🌹 Wind Rose at Selected Location</div>", unsafe_allow_html=True)
        cr, ct2 = st.columns([1,1])
        with cr:
            st.plotly_chart(build_wind_rose(wds, sel_lat, sel_lon), use_container_width=True)
        with ct2:
            sp_all = wds["speed"].isel(lat=li_w,lon=lo_w).values
            u_all  = wds["u10"].isel(lat=li_w,lon=lo_w).values
            v_all  = wds["v10"].isel(lat=li_w,lon=lo_w).values
            sdf = pd.DataFrame({
                "Stat":       ["Mean","Std Dev","P25","Median","P75","Max"],
                "Speed (m/s)":[f"{sp_all.mean():.2f}",f"{sp_all.std():.2f}",
                               f"{np.percentile(sp_all,25):.2f}",f"{np.median(sp_all):.2f}",
                               f"{np.percentile(sp_all,75):.2f}",f"{sp_all.max():.2f}"],
                "U (m/s)":    [f"{u_all.mean():.2f}",f"{u_all.std():.2f}",
                               f"{np.percentile(u_all,25):.2f}",f"{np.median(u_all):.2f}",
                               f"{np.percentile(u_all,75):.2f}",f"{u_all.max():.2f}"],
                "V (m/s)":    [f"{v_all.mean():.2f}",f"{v_all.std():.2f}",
                               f"{np.percentile(v_all,25):.2f}",f"{np.median(v_all):.2f}",
                               f"{np.percentile(v_all,75):.2f}",f"{v_all.max():.2f}"],
            })
            st.markdown(f"<br><b style='color:{MUTED};font-size:.8rem'>LOCAL WIND STATISTICS</b>", unsafe_allow_html=True)
            st.dataframe(sdf, hide_index=True, use_container_width=True)

    # Wind Time-Series
    if show_wts:
        st.markdown("<div class='sec-header'>📈 Wind Time-Series at Selected Location</div>", unsafe_allow_html=True)
        st.plotly_chart(build_wind_timeseries(wds, sel_lat, sel_lon), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
src_badge = f"<b style='color:{GREEN}'>📁 {uploaded_nc.name}</b>" if using_upload else f"<b style='color:{ACCENT}'>🧪 Demo Data</b>"
st.markdown(f"""
<p style='text-align:center;color:{MUTED};font-size:.75rem;font-family:Space Mono,monospace'>
  PyClimaExplorer &nbsp;·&nbsp; TECHNEX '26 &nbsp;·&nbsp; IIT (BHU) &nbsp;·&nbsp;
  Data: {src_badge} &nbsp;·&nbsp;
  ERA5 data: <a href='https://cds.climate.copernicus.eu' style='color:{ACCENT}'>cds.climate.copernicus.eu</a>
</p>
""", unsafe_allow_html=True)
