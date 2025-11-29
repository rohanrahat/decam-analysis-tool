"""
Enhanced plotting utilities with tile-based background images
Uses Legacy Survey's tile service for fast, scalable background images
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from astropy.coordinates import SkyCoord
import astropy.units as u
from io import BytesIO
from PIL import Image
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
import math


# ============================================================================
# SLIPPY MAP TILE CALCULATIONS
# ============================================================================

def latlon_to_tile(lat, lon, zoom):
    """
    Convert latitude/longitude to tile coordinates at given zoom level.
    Based on standard slippy map formulas.
    
    Parameters
    ----------
    lat : float
        Latitude in degrees
    lon : float
        Longitude in degrees  
    zoom : int
        Zoom level (0 = whole world in 1 tile)
    
    Returns
    -------
    x, y : float
        Tile coordinates (can be fractional)
    """
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def tile_to_latlon(x, y, zoom):
    """
    Convert tile coordinates to latitude/longitude.
    
    Parameters
    ----------
    x, y : float
        Tile coordinates
    zoom : int
        Zoom level
    
    Returns
    -------
    lat, lon : float
        Latitude and longitude in degrees
    """
    n = 2.0 ** zoom
    lon = x / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * y / n)))
    lat = math.degrees(lat_rad)
    return lat, lon


def get_tiles_for_bbox(ra_min, ra_max, dec_min, dec_max, zoom):
    """
    Get list of tiles that cover a bounding box.
    
    Parameters
    ----------
    ra_min, ra_max : float
        RA bounds in degrees
    dec_min, dec_max : float
        Dec bounds in degrees
    zoom : int
        Zoom level
    
    Returns
    -------
    tiles : list of dict
        List of tile info: {'x': int, 'y': int, 'zoom': int, 'bounds': (ra_min, ra_max, dec_min, dec_max)}
    """
    # Convert RA/Dec to tile coordinates
    # Note: RA is longitude, Dec is latitude
    x_min, y_max = latlon_to_tile(dec_min, ra_min, zoom)
    x_max, y_min = latlon_to_tile(dec_max, ra_max, zoom)
    
    # Get integer tile bounds
    tile_x_min = int(math.floor(x_min))
    tile_x_max = int(math.floor(x_max))
    tile_y_min = int(math.floor(y_min))
    tile_y_max = int(math.floor(y_max))
    
    # Generate list of tiles
    tiles = []
    for tx in range(tile_x_min, tile_x_max + 1):
        for ty in range(tile_y_min, tile_y_max + 1):
            # Calculate bounds for this tile
            lat_north, lon_west = tile_to_latlon(tx, ty, zoom)
            lat_south, lon_east = tile_to_latlon(tx + 1, ty + 1, zoom)
            
            tiles.append({
                'x': tx,
                'y': ty,
                'zoom': zoom,
                'bounds': (lon_west, lon_east, lat_south, lat_north)  # (ra_min, ra_max, dec_min, dec_max)
            })
    
    return tiles


def choose_zoom_level(ra_range, dec_range, max_tiles=50):
    """
    Choose appropriate zoom level based on field size.
    
    Parameters
    ----------
    ra_range, dec_range : float
        Field size in degrees
    max_tiles : int
        Maximum number of tiles to fetch
    
    Returns
    -------
    zoom : int
        Recommended zoom level
    """
    # Try different zoom levels and pick the one that gives reasonable tile count
    for zoom in range(3, 11):
        # Estimate tile count
        tiles_wide = math.ceil(ra_range * 2**zoom / 360)
        tiles_tall = math.ceil(dec_range * 2**zoom / 360)
        total_tiles = tiles_wide * tiles_tall
        
        if total_tiles <= max_tiles:
            best_zoom = zoom
        else:
            break
    
    # Use the highest zoom that stays under max_tiles
    return best_zoom


# ============================================================================
# TILE FETCHING
# ============================================================================

def fetch_tile(tile_info, layer='ls-dr9-south', timeout=10):
    """
    Fetch a single tile image from Legacy Survey.
    
    Parameters
    ----------
    tile_info : dict
        Tile information with 'x', 'y', 'zoom' keys
    layer : str
        Layer name (e.g., 'ls-dr9-south', 'ls-dr10-south', 'ls-dr9-north')
    timeout : int
        Request timeout in seconds
    
    Returns
    -------
    image : PIL.Image or None
        Tile image, or None if fetch failed
    bounds : tuple
        (ra_min, ra_max, dec_min, dec_max) for this tile
    """
    x = tile_info['x']
    y = tile_info['y']
    zoom = tile_info['zoom']
    bounds = tile_info['bounds']
    
    # Map layer names to AWS S3 URLs
    # Based on legacysurvey/imagine source code
    layer_urls = {
        'ls-dr10-south': 'https://s3.us-west-2.amazonaws.com/dr10-south.legacysurvey.org',
        'ls-dr9-south': 'https://s3.us-west-2.amazonaws.com/dr9-south.legacysurvey.org',
        'ls-dr9-north': 'https://s3.us-west-2.amazonaws.com/dr9.legacysurvey.org',
        'ls-dr8-south': 'https://s3.us-west-2.amazonaws.com/dr8-south.legacysurvey.org',
        'ls-dr8-north': 'https://s3.us-west-2.amazonaws.com/dr8.legacysurvey.org',
    }
    
    # Get base URL for this layer
    base_url = layer_urls.get(layer)
    if base_url is None:
        print(f"  Warning: Unknown layer '{layer}', defaulting to ls-dr9-south")
        base_url = layer_urls['ls-dr9-south']
    
    # Construct tile URL
    # Format: https://s3.us-west-2.amazonaws.com/dr9-south.legacysurvey.org/{z}/{x}/{y}.jpg
    url = f"{base_url}/{zoom}/{x}/{y}.jpg"
    
    try:
        # Fetch tile
        with urllib.request.urlopen(url, timeout=timeout) as response:
            img_data = response.read()
            img = Image.open(BytesIO(img_data))
            return img, bounds
    except (urllib.error.URLError, urllib.error.HTTPError, Exception) as e:
        print(f"  Warning: Failed to fetch tile {zoom}/{x}/{y}: {e}")
        return None, bounds


def fetch_tiles_parallel(tiles, layer='ls-dr9', max_workers=5):
    """
    Fetch multiple tiles in parallel.
    
    Parameters
    ----------
    tiles : list
        List of tile info dicts
    layer : str
        Layer name
    max_workers : int
        Number of parallel requests
    
    Returns
    -------
    tile_images : list
        List of (image, bounds) tuples
    """
    tile_images = []
    
    print(f"Fetching {len(tiles)} tiles from {layer}...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tile fetches
        future_to_tile = {
            executor.submit(fetch_tile, tile, layer): tile 
            for tile in tiles
        }
        
        # Collect results as they complete
        completed = 0
        for future in as_completed(future_to_tile):
            img, bounds = future.result()
            if img is not None:
                tile_images.append((img, bounds))
            completed += 1
            if completed % 5 == 0 or completed == len(tiles):
                print(f"  Progress: {completed}/{len(tiles)} tiles")
    
    print(f"Successfully fetched {len(tile_images)}/{len(tiles)} tiles")
    return tile_images


# ============================================================================
# BACKGROUND IMAGE CREATION
# ============================================================================

def create_background_from_tiles(ra_min, ra_max, dec_min, dec_max, layer='ls-dr9-south', zoom=None):
    """
    Create background image from Legacy Survey tiles.
    
    Parameters
    ----------
    ra_min, ra_max : float
        RA bounds in degrees
    dec_min, dec_max : float
        Dec bounds in degrees
    layer : str
        Legacy Survey layer ('ls-dr9-south', 'ls-dr10-south', 'ls-dr9-north', etc.)
    zoom : int or None
        Zoom level (auto-calculated if None)
    
    Returns
    -------
    img_rgb : ndarray or None
        RGB image array, or None if failed
    extent : list
        [ra_max, ra_min, dec_min, dec_max] for imshow
    """
    ra_range = ra_max - ra_min
    dec_range = dec_max - dec_min
    
    # Choose zoom level if not specified
    if zoom is None:
        zoom = choose_zoom_level(ra_range, dec_range)
    
    print(f"\nFetching tiled background:")
    print(f"  Field: {ra_range:.2f}° × {dec_range:.2f}°")
    print(f"  Zoom level: {zoom}")
    
    # Get tiles needed
    tiles = get_tiles_for_bbox(ra_min, ra_max, dec_min, dec_max, zoom)
    print(f"  Tiles needed: {len(tiles)}")
    
    if len(tiles) > 100:
        print(f"  Warning: {len(tiles)} tiles is a lot! Consider using a lower zoom level.")
        print(f"  Recommended zoom: {zoom - 1} or {zoom - 2}")
        return None, [ra_max, ra_min, dec_min, dec_max]
    
    # Fetch tiles
    tile_images = fetch_tiles_parallel(tiles, layer=layer, max_workers=10)
    
    if not tile_images:
        print("  Error: No tiles fetched successfully")
        return None, [ra_max, ra_min, dec_min, dec_max]
    
    # For now, just return the tiles to be plotted individually
    # (This is simpler than stitching into one big image)
    return tile_images, [ra_max, ra_min, dec_min, dec_max]


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_coverage_with_tiles(df, target_name, filters=['u', 'g', 'r', 'i', 'z'], 
                             target_dithers=12, output_file='coverage_map.png',
                             layer='ls-dr9-south', show_background=True, tile_alpha=0.6,
                             filter_column='ifilter'):
    """
    Create coverage map with tiled background image.
    
    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame with observation data (must have 'ra', 'dec', filter column)
    target_name : str
        Target name for plot title
    filters : list
        List of filters to plot
    target_dithers : int
        Target number of dithers per tile
    output_file : str
        Output filename
    layer : str
        Legacy Survey layer for background ('ls-dr9-south', 'ls-dr10-south', etc.)
    show_background : bool
        Whether to show background image
    tile_alpha : float
        Alpha transparency for background tiles (0=transparent, 1=opaque)
    filter_column : str
        Name of filter column in DataFrame (default: 'ifilter')
    """
    # Get field bounds
    ra_min, ra_max = df['ra'].min(), df['ra'].max()
    dec_min, dec_max = df['dec'].min(), df['dec'].max()
    
    # Add padding
    ra_padding = (ra_max - ra_min) * 0.05
    dec_padding = (dec_max - dec_min) * 0.05
    ra_min -= ra_padding
    ra_max += ra_padding
    dec_min -= dec_padding
    dec_max += dec_padding
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Fetch and plot background tiles if requested
    if show_background:
        try:
            tile_images, extent = create_background_from_tiles(
                ra_min, ra_max, dec_min, dec_max, layer=layer
            )
            
            if tile_images and isinstance(tile_images, list):
                print(f"Plotting {len(tile_images)} background tiles...")
                # Plot each tile
                for img, bounds in tile_images:
                    # Convert PIL image to numpy array
                    img_array = np.array(img)
                    
                    # Plot tile at correct position
                    # extent for imshow = [left, right, bottom, top]
                    # For RA (longitude), we flip it: [ra_max, ra_min, dec_min, dec_max]
                    tile_extent = [bounds[1], bounds[0], bounds[2], bounds[3]]
                    
                    ax.imshow(img_array, extent=tile_extent, aspect='auto', 
                             alpha=tile_alpha, zorder=0, interpolation='bilinear')
        except Exception as e:
            print(f"Warning: Failed to fetch background tiles: {e}")
            print("Continuing without background image...")
    
    # Plot DECam footprints
    # Define colors for each filter
    filter_colors = {
        'u': '#4C00FF',  # Purple
        'g': '#00A8FF',  # Blue
        'r': '#00FF41',  # Green
        'i': '#FFD700',  # Gold
        'z': '#FF4500'   # Red-orange
    }
    
    # Plot footprints for each filter
    for filt in filters:
        df_filt = df[df[filter_column] == filt]
        if len(df_filt) == 0:
            continue
        
        color = filter_colors.get(filt, 'gray')
        
        for _, row in df_filt.iterrows():
            # Approximate DECam footprint as rectangle
            # DECam is ~2.2° diameter, we'll use a square approximation
            width = 1.1  # degrees
            height = 1.1
            
            # Center the rectangle on RA, Dec
            rect = Rectangle(
                (row['ra'] - width/2, row['dec'] - height/2),
                width, height,
                linewidth=0.5,
                edgecolor=color,
                facecolor=color,
                alpha=0.3,
                zorder=1
            )
            ax.add_patch(rect)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=filter_colors.get(f, 'gray'), alpha=0.3, 
              edgecolor=filter_colors.get(f, 'gray'), label=f'{f} ({len(df[df[filter_column]==f])} obs)')
        for f in filters if len(df[df[filter_column] == f]) > 0
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    # Set axis labels and title
    ax.set_xlabel('R.A. (deg)', fontsize=12)
    ax.set_ylabel('Dec (deg)', fontsize=12)
    ax.set_title(f'DECam Survey Coverage\nTarget: {target_name}', fontsize=14, fontweight='bold')
    
    # Set limits (RA increases to the left in astronomy)
    ax.set_xlim(ra_max, ra_min)
    ax.set_ylim(dec_min, dec_max)
    
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nSaved coverage map to: {output_file}")


# ============================================================================
# MAIN FUNCTION FOR TESTING
# ============================================================================

if __name__ == "__main__":
    # Test tile calculations
    print("Testing tile system...")
    
    # Example: NGC 1553 field
    ra_min, ra_max = 66, 76
    dec_min, dec_max = -57, -51
    
    # Test zoom level selection
    zoom = choose_zoom_level(ra_max - ra_min, dec_max - dec_min)
    print(f"\nField: {ra_max - ra_min}° × {dec_max - dec_min}°")
    print(f"Recommended zoom: {zoom}")
    
    # Test tile calculation
    tiles = get_tiles_for_bbox(ra_min, ra_max, dec_min, dec_max, zoom)
    print(f"Tiles needed: {len(tiles)}")
    print(f"First few tiles: {tiles[:3]}")
    
    # Test fetching one tile
    print("\nTesting tile fetch...")
    if tiles:
        img, bounds = fetch_tile(tiles[0], layer='ls-dr9')
        if img:
            print(f"Successfully fetched tile: {img.size}")
            print(f"Tile bounds: {bounds}")