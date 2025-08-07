# MAESTRO: Mars Airfield Evaluation and Survey Tool for Rotorcraft Operations

MAESTRO is a mission planning tool I developed at NASA Ames that supports rotorcraft operations on Mars by identifying safe landing zones, evaluating terrain constraints, and visualizing topography using HiRISE digital terrain models (DTMs). MAESTRO enables intelligent path planning by rendering 3D terrain and highlighting candidate airfields based on slope and size criteria. You can find more information on my website visudchang.com.

## Setup Instructions

1. Install dependencies:

   MAESTRO requires Python 3.8+ and the following Python packages:
   - numpy
   - plotly
   - rasterio
   - pyproj
   - scipy
   - dash
   - pandas
   - scikit-image
   - Pillow

   You can install them using:

   pip install -r requirements.txt

2. Obtain HiRISE Terrain Data:

   MAESTRO uses high-resolution Mars DTMs from the University of Arizona’s HiRISE website.

   - Visit: https://uahirise.org/dtm/
   - Download a DTM archive (look for .IMG or .JP2 format with DTEEC or DTEED prefix)

3. Convert the DTM to a GeoTIFF (.tif):

   Use gdal_translate to convert the downloaded image to a format MAESTRO can process:

   gdal_translate input.IMG output.tif

   Or, if using .JP2:

   gdal_translate input.JP2 output.tif

4. Place the GeoTIFF file in your MAESTRO directory:

   Rename or reference it as needed in the code. By default, MAESTRO looks for:

   tif_path = "Light-Toned_Outcrops_in_Noctis_Region.tif"

   You can replace this with your own GeoTIFF filename if needed.

5. Download the DTM preview as a jpg:

   Rename or reference it as needed in the code. By default, MAESTRO looks for:

   minimap_path = "Light-Toned_Outcrops_in_Noctis_Region.jpg"

## Running the App

To launch the interactive Dash app:

   python app.py

Then open your browser to: http://localhost:8050

You’ll see an interactive 3D terrain viewer, minimap, and tools to analyze topography and identify landing zones.

## Input Parameters

The following input parameters can be adjusted at the top of the script:

   initial_lat, initial_lon = -7.62070, -93.24490
   box_km = 0.5
   px_bound = 1000
   ds_step = 2

Definitions:
- initial_lat, initial_lon: Center latitude and longitude (in degrees) for the default terrain crop.
- box_km: Width of the square terrain crop in kilometers.
- px_bound: Maximum pixel resolution allowed before downsampling is applied.
- ds_step: Downsampling factor; e.g., 2 keeps every other pixel to reduce computation and improve performance.

The 3D terrain visualization also uses lighting controls to tweak visual appearance:

   lighting = dict(
       ambient=0.5,
       diffuse=0.5,
       specular=0.2,
       roughness=0.7,
       fresnel=0.1
   )

## Project Structure

MAESTRO/
├── app.py                                  # Main Dash application
├── Light-Toned_Outcrops_in_Noctis_Region.tif   # Example GeoTIFF
├── Light-Toned_Outcrops_in_Noctis_Region.jpg   # minimap image
├── airfield_centers_latlon.csv            # Output airfield center data
├── requirements.txt                        # Python dependencies

## Features

- Interactive 3D terrain viewer with zoom, pan, and lighting controls
- Automated detection of viable airfields (10m radius, <10° slope)
- Dynamic vertical exaggeration (Z-scale)
- Coordinate-based route profiling with elevation and slope analysis
- Export of detected airfield coordinates as CSV

## Acknowledgements

This work was funded by the NASA Berkeley Summer Scholars program including the Aerospace Engineering program at UC Berkeley. MAESTRO uses data from the HiRISE mission operated by NASA/JPL/University of Arizona.
