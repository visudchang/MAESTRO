import numpy as np
import plotly.graph_objects as go
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from pyproj import Transformer
from scipy.ndimage import uniform_filter1d, generic_filter
import os
from dash import Dash, dcc, html, ctx
from dash.dependencies import Input, Output, State
import dash
from pyproj import Geod
import pandas as pd
from scipy.spatial import cKDTree
import base64
from PIL import Image
import time
from skimage.transform import resize
import sys
import json

# Mars Airfield Evaluation and Survey Tool for Rotorcraft Operations (MAESTRO)
# MAESTRO analyzes topography and routes across terrain to generate traversal plans and identify safe landing sites.

# -------Input Parameters------- #
# Initial center, box_km is the size of square.
# px_bound is at what limit the terrain is downscaled, and ds_step is the downscale factor
initial_lat, initial_lon = -7.62070, -93.24490
box_km = 0.5
px_bound = 1000
ds_step = 2

lighting=dict(
    ambient=0.5,      # Lower = more shadow contrast
    diffuse=0.5,      # High = smoother shading
    specular=0.2,     # Slight reflection
    roughness=0.7,    # Matte surface
    fresnel=0.1       # Minimal edge glow
)
# ------------------------------ #

mars_geod = Geod(a=3389500, b=3389500)
airfield_points = []

mars_geographic = "+proj=longlat +a=3389574.3490888 +b=3389574.3490888 +no_defs"

# Helper functions
def interpolate_path(lat1, lon1, lat2, lon2, n_points=1000):
    lats = np.linspace(lat1, lat2, n_points)
    lons = np.linspace(lon1, lon2, n_points)
    return lats, lons

def sample_elevation(lats, lons, dtm_path):
    with rasterio.open(dtm_path) as src:
        transformer = Transformer.from_crs(mars_geographic, src.crs, always_xy=True)
        xs, ys = transformer.transform(lons, lats)
        coords = list(zip(xs, ys))
        elev = [x[0] for x in src.sample(coords)]
    return np.array(elev)

def compute_distance_profile(lats, lons):
    dist = [0]
    for i in range(1, len(lats)):
        _, _, d = mars_geod.inv(lons[i-1], lats[i-1], lons[i], lats[i])
        dist.append(dist[-1] + d)
    return np.array(dist)

def compute_slope_percent(elev, dist):
    dz = np.gradient(elev)
    dx = np.gradient(dist)
    return 100 * dz / dx

def compute_slope_degrees(elev, dist):
    dz = np.gradient(elev)
    dx = np.gradient(dist)
    slope_rad = np.arctan2(dz, dx)
    return np.degrees(slope_rad)

def downsample_uniform(terrain, X_grid, Y_grid, lats, lons, step):
    terrain_ds = terrain[::step, ::step]
    X_grid_ds = X_grid[::step, ::step]
    Y_grid_ds = Y_grid[::step, ::step]
    lats_ds = lats[::step, ::step]
    lons_ds = lons[::step, ::step]
    return terrain_ds, X_grid_ds, Y_grid_ds, lats_ds, lons_ds

# === Cropping function ===
def crop_tif_by_latlon(tif_path, lat, lon, box_km=5):
    print(f"Using DEM file: {tif_path}")
    with rasterio.open(tif_path) as src:
        transformer = Transformer.from_crs(mars_geographic, src.crs, always_xy=True)
        reverse = Transformer.from_crs(src.crs, mars_geographic, always_xy=True)

        x, y = transformer.transform(lon, lat)
        half = (box_km * 1000) / 2
        x_min, x_max = x - half, x + half
        y_min, y_max = y - half, y + half

        window = from_bounds(x_min, y_min, x_max, y_max, src.transform)
        data = src.read(1, window=window, resampling=Resampling.bilinear)
        if data.size == 0:
            ll_lon, ll_lat = reverse.transform(src.bounds.left, src.bounds.bottom)
            ur_lon, ur_lat = reverse.transform(src.bounds.right, src.bounds.top)
            print(f"TIFF bounds (lat/lon): ({ll_lat:.4f}, {ll_lon:.4f}) to ({ur_lat:.4f}, {ur_lon:.4f})")
            raise ValueError("Cropped data is empty — check coordinates or image bounds.")
        scale = src.scales[0] if src.scales else 1.0
        offset = src.offsets[0] if src.offsets else 0.0
        data = data.astype(np.float64) * scale + offset
        data = data.astype(np.float64) 
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
        else:
            data[data < -1e20] = np.nan  # fallback

        print(f"Num NaNs after cleaning: {np.isnan(data).sum()}")

        # data = gaussian_filter(data, sigma=2.0)
        cropped_transform = src.window_transform(window)

        # Also generate lat/lon for labeling
        cols, rows = np.meshgrid(np.arange(data.shape[1]), np.arange(data.shape[0]))
        xs = cropped_transform.c + cropped_transform.a * cols + cropped_transform.b * rows
        ys = cropped_transform.f + cropped_transform.d * cols + cropped_transform.e * rows
        lons, lats = reverse.transform(xs, ys)

    # Optional: convert bounds to lat/lon
    ll_lon, ll_lat = reverse.transform(src.bounds.left, src.bounds.bottom)
    ur_lon, ur_lat = reverse.transform(src.bounds.right, src.bounds.top)
    print(f"TIFF bounds (lat/lon): ({ll_lat:.4f}, {ll_lon:.4f}) to ({ur_lat:.4f}, {ur_lon:.4f})")

    return data, cropped_transform, lons, lats, src.crs

def identify_airfields(terrain, transform, terrain_crs, slope_thresh_deg=10, radius_m=10):

    # Convert slope threshold to radians
    slope_thresh_rad = np.deg2rad(slope_thresh_deg)

    # Compute slope from elevation data
    dy, dx = np.gradient(terrain, transform.e, transform.a)
    slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
    slope_rad[np.isnan(terrain)] = np.nan

    # Create circular mask
    resolution = transform.a
    # Create square footprint
    half_width_px = max(1, int(np.round((10 / 2) / resolution)))  # 10 meters total width
    square_mask = np.ones((2 * half_width_px + 1, 2 * half_width_px + 1), dtype=bool)
    footprint_size = square_mask.sum()

    def all_within_thresh(values):
        finite_vals = values[np.isfinite(values)]
        return np.all(finite_vals < slope_thresh_rad) and finite_vals.size == footprint_size

    stride = 3
    airfield_mask = np.zeros_like(slope_rad, dtype=bool)

    for y in range(half_width_px, slope_rad.shape[0] - half_width_px, stride):
        for x in range(half_width_px, slope_rad.shape[1] - half_width_px, stride):
            window = slope_rad[y - half_width_px : y + half_width_px + 1,
                            x - half_width_px : x + half_width_px + 1]
            if np.all(np.isfinite(window)) and np.all(window < slope_thresh_rad):
                airfield_mask[y, x] = True

    num_airfields = np.sum(airfield_mask)
    print(f"Airfield pixels detected: {num_airfields}")

    # Extract airfield coordinates (row, col)
    yy, xx = np.where(airfield_mask)

    # Convert pixel coords to projected x, y (East/North in meters)
    xs = transform.c + transform.a * xx + transform.b * yy
    ys = transform.f + transform.d * xx + transform.e * yy

    # Convert to lon/lat using the reverse transformer
    transformer = Transformer.from_crs(terrain_crs, mars_geographic, always_xy=True)
    lons, lats = transformer.transform(xs, ys)

    # Get elevations
    elevations = terrain[yy, xx]

    global airfield_points
    airfield_points = list(zip(lats, lons, elevations))

    # Save to CSV
    df = pd.DataFrame({
        "Longitude (°)": lons,
        "Latitude (°)": lats,
        "Elevation (m)": elevations
    })
    df.to_csv("airfield_centers_latlon.csv", index=False)

    return airfield_mask

# === Figure generation ===
def create_figure(terrain, transform, terrain_crs, lons, lats, box_km, scale_multiplier=1.0, show_airfields=False, profile_line_data=None):
    height, width = terrain.shape
    X = transform.c + transform.a * np.arange(width)
    Y = transform.f + transform.e * np.arange(height)
    X_grid, Y_grid = np.meshgrid(X, Y)

    # Mask of valid (non-NaN) cells
    valid_mask = ~np.isnan(terrain)

    # Get bounding box of valid region
    valid_rows = np.any(valid_mask, axis=1)
    valid_cols = np.any(valid_mask, axis=0)
    row_start, row_end = np.where(valid_rows)[0][[0, -1]]
    col_start, col_end = np.where(valid_cols)[0][[0, -1]]

    # Crop terrain and grids
    terrain = terrain[row_start:row_end+1, col_start:col_end+1]
    lats = lats[row_start:row_end+1, col_start:col_end+1]
    lons = lons[row_start:row_end+1, col_start:col_end+1]
    X_grid = X_grid[row_start:row_end+1, col_start:col_end+1]
    Y_grid = Y_grid[row_start:row_end+1, col_start:col_end+1]
    
    z_min, z_max = np.nanmin(terrain), np.nanmax(terrain)
    z_tick_vals = np.linspace(z_min, z_max, 5)
    z_tick_labels = [f"{z:.0f} m" for z in z_tick_vals]
    z_plot_vals = z_tick_vals * scale_multiplier

    lon_labels = f"Lon: {lons[0, 0]:.4f}° to {lons[0, -1]:.4f}°"
    lat_labels = f"Lat: {lats[0, 0]:.4f}° to {lats[-1, 0]:.4f}°"

    x_range = np.max(X_grid) - np.min(X_grid)
    y_range = np.max(Y_grid) - np.min(Y_grid)
    z_range = (z_max - z_min) * scale_multiplier

    max_xy = max(x_range, y_range)

    aspect_x = x_range / max_xy
    aspect_y = y_range / max_xy

    x_offset = np.min(X_grid)
    y_offset = np.min(Y_grid)

    x_vals = np.arange(0, np.max(X_grid) - x_offset, 100)
    y_vals = np.arange(0, np.max(Y_grid) - y_offset, 100)

    x_tickvals = x_vals + x_offset
    y_tickvals = y_vals + y_offset

    x_ticktext = [str(int(x)) for x in x_vals]
    y_ticktext = [str(int(y)) for y in y_vals]

    airfield_mask = identify_airfields(terrain, transform, terrain_crs)

    if np.any(airfield_mask):
        print(f"Airfield mask has {np.sum(airfield_mask)} valid pixels.")

        # Also add bright green scatter points at airfield centers
        yy, xx = np.where(airfield_mask)
        # Extract lat/lon for those points
        lat_vals = lats[yy, xx]
        lon_vals = lons[yy, xx]

        Z_scaled = terrain * scale_multiplier

        dy, dx = np.gradient(terrain, transform.e, transform.a)
        slope_deg = np.rad2deg(np.arctan(np.sqrt(dx**2 + dy**2)))

        slope_vals = slope_deg[yy, xx]
        customdata = np.stack([lat_vals, lon_vals, slope_vals], axis=-1)

    print("terrain.shape", terrain.shape)
    if terrain.shape[0] > px_bound or terrain.shape[1] > px_bound:
        yy_ds = (yy // ds_step).astype(int)
        xx_ds = (xx // ds_step).astype(int)
        terrain, X_grid, Y_grid, lats, lons = downsample_uniform(
            terrain, X_grid, Y_grid, lats, lons, step=ds_step
        )
        print(f"[Plotting] Downsampled uniformly. New shape: {terrain.shape}")
    else:
        yy_ds = yy
        xx_ds = xx

    Z_scaled = terrain * scale_multiplier

    dy, dx = np.gradient(terrain, transform.e, transform.a)
    slope_deg = np.rad2deg(np.arctan(np.sqrt(dx**2 + dy**2)))

    customdata = np.stack([lats, lons, slope_deg], axis=-1)
   
    surface = go.Surface(
        z=Z_scaled,
        x=X_grid,
        y=Y_grid,
        surfacecolor=terrain,
        colorscale='Earth',
        lighting=lighting,
        reversescale=True,
        showscale=True,
        cmin=np.nanmin(terrain),
        cmax=np.nanmax(terrain),
        customdata=customdata,
        hovertemplate=
            "Lat: %{customdata[0]:.5f}°<br>" +
            "Lon: %{customdata[1]:.5f}°<br>" +
            "Slope: %{customdata[2]:.2f}°<br>" +
            "Elevation: %{z:.2f} m<extra></extra>"
    )

    fig = go.Figure(data=[surface])
    # === Identify viable airfield zones ===
    if show_airfields:
        if np.any(airfield_mask):
            fig.add_trace(go.Scatter3d(
                x=X_grid[yy_ds, xx_ds],
                y=Y_grid[yy_ds, xx_ds],
                z=Z_scaled[yy_ds, xx_ds] + 1,
                mode='markers',
                marker=dict(size=2, color='lime', opacity=0.6),
                name='Airfield Centers',
                customdata=customdata,
                hoverinfo='skip'
            ))
        else:
            print("No airfields detected.")

    if profile_line_data:
        lat_line = np.array(profile_line_data["lats"])
        lon_line = np.array(profile_line_data["lons"])

        print("Adding profile path to 3D terrain...")
        print(f"Received {len(lat_line)} points.")

        # Convert lat/lon to projected X/Y using transform
        transformer = Transformer.from_crs(mars_geographic, terrain_crs, always_xy=True)

        x_line, y_line = transformer.transform(lon_line, lat_line)
        z_line = sample_elevation(lat_line, lon_line, tif_path) * scale_multiplier

        fig.add_trace(go.Scatter3d(
            x=x_line,
            y=y_line,
            z=z_line,
            mode='lines',
            line=dict(color='red', width=5),
            name="Profile Path",
            hoverinfo='skip',
            showlegend=False
        ))

    fig.update_layout(
        title=f"3D Mars Terrain Crop ({box_km:.1f}km Scale, Z Scale = {scale_multiplier:.2f})<br><sub>{lon_labels} | {lat_labels}</sub>",
        scene=dict(
            xaxis_title="Δ East (m)",
            yaxis_title="Δ North (m)",
            zaxis_title="Elevation (m)",
            xaxis=dict(
                title="Δ East (m)",
                tickvals=x_tickvals.tolist(),
                ticktext=x_ticktext
            ),
            yaxis=dict(
                title="Δ North (m)",
                tickvals=y_tickvals.tolist(),
                ticktext=y_ticktext
            ),
            zaxis=dict(
                tickvals=z_plot_vals.tolist(),
                ticktext=z_tick_labels
            ),
            aspectmode="manual",
            aspectratio=dict(x=aspect_x, y=aspect_y, z=z_range / x_range if x_range > 0 else 1)
        ),
        autosize=True,
        margin=dict(l=0, r=0, b=0, t=60)
    )
    return fig

# === Load terrain ===
tif_path = os.path.join(os.path.dirname(__file__), "Light-Toned_Outcrops_in_Noctis_Region.tif")
minimap_path = os.path.join(os.path.dirname(__file__), "Light-Toned_Outcrops_in_Noctis_Region.jpg")

def load_minimap_as_base64(path):
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    return f"data:image/jpeg;base64,{encoded}"

minimap_image_base64 = load_minimap_as_base64(minimap_path)

# === Dash App ===
app = Dash(__name__)
app.title = "MAESTRO"

app.layout = html.Div([
    dcc.Store(id="center-coord", data={"lat": initial_lat, "lon": initial_lon}),
    dcc.Store(id="profile-line-data"),
    html.H2("Mars Airfield Evaluation and Survey Tool for Rotorcraft Operations (MAESTRO)"),

    html.Div([
        html.Button("↑ North", id="btn-north"),
        html.Button("↓ South", id="btn-south"),
        html.Button("← West", id="btn-west"),
        html.Button("→ East", id="btn-east"),
    ], style={"display": "flex", "gap": "10px", "margin": "10px"}),

    html.Div([
        dcc.Graph(id="terrain-plot", config={"displayModeBar": True}, style={"flex": "1"}),
        html.Div([
            html.H4("Minimap Viewer"),
            html.Img(src=minimap_image_base64, style={"width": "100%", "height": "auto", "border": "1px solid black"})
        ], style={"width": "220px", "marginLeft": "20px"})
    ], style={"display": "flex", "flexDirection": "row", "alignItems": "flex-start"}),

    html.Label("Vertical Exaggeration (Z Scale Multiplier)"),
    dcc.Slider(
        id="z-scale-slider",
        min=0.1,
        max=10,
        value=1.0,
        step=0.1,
        marks={i: str(i) for i in range(1, 11)},
        tooltip={"placement": "bottom", "always_visible": True}
    ),
    html.Br(),
    dcc.Checklist(
        id="airfield-toggle",
        options=[{"label": "Show Airfields", "value": "show"}],
        value=["show"],
        style={"margin-top": "10px"}
    ),
    html.Div([
        html.H4("Topographic Profile"),
        html.Label("Enter coordinates (lat1, lon1, lat2, lon2):"),
        dcc.Input(id="lat1", type="number", placeholder="Lat1", step=0.00001),
        dcc.Input(id="lon1", type="number", placeholder="Lon1", step=0.00001),
        dcc.Input(id="lat2", type="number", placeholder="Lat2", step=0.00001),
        dcc.Input(id="lon2", type="number", placeholder="Lon2", step=0.00001),
        html.Button("Generate Profile", id="profile-button", n_clicks=0),
        dcc.Graph(id="profile-plot")
    ], style={"margin-top": "20px"})
], style={"padding": "20px", "fontFamily": "Verdana"})

@app.callback(
    Output("center-coord", "data"),
    [Input("btn-north", "n_clicks"),
     Input("btn-south", "n_clicks"),
     Input("btn-west", "n_clicks"),
     Input("btn-east", "n_clicks")],
    State("center-coord", "data"),
    prevent_initial_call=True
)
def update_coords(n_north, n_south, n_west, n_east, center):
    if not ctx.triggered:
        raise dash.exceptions.PreventUpdate
    button_id = ctx.triggered_id
    delta = 0.004
    lat, lon = center["lat"], center["lon"]
    if button_id == "btn-north":
        lat += delta
    elif button_id == "btn-south":
        lat -= delta
    elif button_id == "btn-west":
        lon -= delta
    elif button_id == "btn-east":
        lon += delta
    return {"lat": lat, "lon": lon}

@app.callback(
    Output("terrain-plot", "figure"),
    [Input("center-coord", "data"),
     Input("z-scale-slider", "value"),
     Input("airfield-toggle", "value"),
     Input("profile-line-data", "data")]
)
def update_figure(center, z_scale_multiplier, airfield_toggle, profile_line_data):
    lat = center["lat"]
    lon = center["lon"]
    terrain_data, terrain_transform, terrain_lons, terrain_lats, terrain_crs = crop_tif_by_latlon(tif_path, lat, lon, box_km)

    show_airfields = "show" in airfield_toggle
    start = time.time()
    fig = create_figure(
        terrain_data,
        terrain_transform,
        terrain_crs,
        terrain_lons,
        terrain_lats,
        box_km,
        scale_multiplier=z_scale_multiplier,
        show_airfields=show_airfields,
        profile_line_data=profile_line_data
    )
    print(f"[Timing] create_figure: {time.time() - start:.2f}s")

    fig_json = fig.to_plotly_json()
    size_kb = sys.getsizeof(json.dumps(fig_json)) / 1024
    print(f"[Dash] Serialized figure size: {size_kb:.1f} KB")

    return fig

@app.callback(
    [Output("profile-plot", "figure"),
     Output("profile-line-data", "data")],
    Input("profile-button", "n_clicks"),
    [State("lat1", "value"), State("lon1", "value"),
     State("lat2", "value"), State("lon2", "value")]
)

def update_profile(n_clicks, lat1, lon1, lat2, lon2):
    if None in (lat1, lon1, lat2, lon2) or n_clicks == 0:
        return go.Figure(), None

    print("Generating profile...")
    lats, lons = interpolate_path(lat1, lon1, lat2, lon2)
    print(f"Interpolated {len(lats)} points.")
    
    elev = sample_elevation(lats, lons, tif_path)
    print(f"Sampled elevation: min={np.min(elev):.2f}, max={np.max(elev):.2f}")

    dist = compute_distance_profile(lats, lons)
    print(f"Total path length: {dist[-1]:.2f} meters")

    slope = compute_slope_degrees(elev, dist)
    print(f"Computed slope: min={np.min(slope):.2f}°, max={np.max(slope):.2f}°")

    fig = go.Figure()

    hazard = np.abs(slope) > 15
    print(f"Total steep points (>15°): {np.sum(hazard)} / {len(hazard)}")
    print(f"Slope sample (deg): {slope[:10]}")
    print(f"Hazard sample (True = steep): {hazard[:10]}")
    print(f"Steep slopes should have abs(slope) > 15")

    # Segment the data into continuous hazard/non-hazard zones
    segments = []
    start = 0
    for i in range(1, len(hazard)):
        if hazard[i] != hazard[i - 1]:
            segments.append((start, i))
            start = i
    segments.append((start, len(hazard)))

    print(f"Detected {len(segments)} segments.")

    seen_colors = set()
    for i, (start, end) in enumerate(segments):
        if i > 0:
            start -= 1  # Overlap to avoid visual gap

        segment_length = dist[end - 1] - dist[start]
        segment_hazard = hazard[start:end]
        is_steep = np.count_nonzero(segment_hazard) > len(segment_hazard) / 2

        color = 'red' if is_steep else 'blue'
        name = 'Steep Region' if color == 'red' else 'Elevation (m)'

        fig.add_trace(go.Scatter(
            x=dist[start:end],
            y=elev[start:end],
            mode='lines',
            line=dict(color=color, width=2),
            name=name,
            showlegend=(name not in seen_colors),
            customdata=np.stack([slope[start:end]], axis=-1),
            hovertemplate=
                "Distance: %{x:.1f} m<br>" +
                "Elevation: %{y:.2f} m<br>" +
                "Slope: %{customdata[0]:.2f}°<extra></extra>"
        ))
        seen_colors.add(name)

    # Step 1: Create smooth rotorcraft path (e.g., 3 meters above ground, smoothed)
    buffer_above = 3.0
    raw_path = elev + buffer_above
    smooth_path = uniform_filter1d(raw_path, size=50)

    # Step 2: Add rotorcraft path as a new trace
    fig.add_trace(go.Scatter(
        x=dist,
        y=smooth_path,
        mode='lines',
        line=dict(color='purple', width=2),
        name='Rotorcraft Path',
        hovertemplate=
            "Distance: %{x:.1f} m<br>" +
            "Rotorcraft Altitude: %{y:.2f} m<extra></extra>",
        showlegend=True
    ))

    airfield_dots_x = []
    airfield_dots_y = []

    print(f"Number of airfield points: {len(airfield_points)}")
    if len(airfield_points) > 0:
        print(f"Sample airfield point: {airfield_points[0]}")

        airfield_coords = np.array([(float(lat), float(lon)) for lat, lon, _ in airfield_points])
        profile_coords = np.column_stack((lats, lons))  # Shape: (1000, 2)

        # Build KDTree on profile points
        tree = cKDTree(profile_coords)

        # Query nearest profile point for each airfield, max 50m
        dists, idxs = tree.query(airfield_coords, distance_upper_bound=50 / 111320)  # 50m in degrees

        # 1 deg ≈ 111.32 km (on Mars it's close enough for small distances)

        # Filter matches
        airfield_dots_x = []
        airfield_dots_y = []
        for dist_val, idx in zip(dists, idxs):
            if idx < len(dist):  # valid match
                airfield_dots_x.append(dist[idx])
                airfield_dots_y.append(elev[idx])

        print(f"Plotting {len(airfield_dots_x)} airfield dots on profile...")

    fig.add_trace(go.Scatter(
        x=airfield_dots_x,
        y=airfield_dots_y,
        mode='markers',
        marker=dict(color='green', size=6, symbol='circle'),
        name='Nearby Airfield',
        hoverinfo='skip'
    ))

    fig.update_layout(
        title="Topographic Profile",
        xaxis_title="Distance (m)",
        yaxis_title="Elevation (m)",
        height=400
    )

    return fig, {"lats": lats.tolist(), "lons": lons.tolist()}

if __name__ == "__main__":
    app.run(debug=True)
