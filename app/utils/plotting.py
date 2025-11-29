"""
DECam Footprint Plotting Utilities - Enhanced Multi-Filter Version

This module contains functions for visualizing DECam survey coverage:
- Multi-filter overlay plots with distinct colors
- Exposure time-binned color gradients
- DECam chip footprint plotting (62-CCD hexagonal array)

Based on DECam footprint tools by Roberto Pablo Munoz, PhD
Licensed under a 3-clause BSD style license
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server use
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Tuple, List
import warnings

warnings.filterwarnings('ignore')


def fetch_dss_background(ra_min, ra_max, dec_min, dec_max):
    """
    Fetch background image from STScI DSS service (fast and reliable)
    Uses the same method as finder_chart_matplotlib3.py
    
    Parameters:
    -----------
    ra_min, ra_max : float
        RA range in degrees
    dec_min, dec_max : float
        Dec range in degrees
    
    Returns:
    --------
    tuple : (image_array, extent) or (None, None) if fetch fails
    """
    try:
        from urllib.parse import urlencode
        from astropy.io import fits
        from astropy.stats import sigma_clip
        from astropy.coordinates import SkyCoord
        
        # Calculate center and size
        ra_center = (ra_min + ra_max) / 2
        dec_center = (dec_min + dec_max) / 2
        
        # Calculate size in degrees
        ra_size = abs(ra_max - ra_min) / np.cos(np.radians(dec_center))
        dec_size = abs(dec_max - dec_min)
        
        # Convert to arcminutes for DSS
        width_arcmin = ra_size * 60
        height_arcmin = dec_size * 60
        
        # Check if too large for DSS (limit to 60 arcmin = 1 degree)
        max_size_arcmin = 60
        if max(width_arcmin, height_arcmin) > max_size_arcmin:
            print(f"Field too large for DSS ({width_arcmin:.1f}' × {height_arcmin:.1f}' > {max_size_arcmin}')")
            print(f"Skipping background image for large mosaic fields")
            return None, None
        
        print(f"Fetching DSS background from STScI...")
        print(f"  Center: ({ra_center:.4f}, {dec_center:.4f})")
        print(f"  Size: {width_arcmin:.1f}' × {height_arcmin:.1f}'")
        
        # Build URL using STScI DSS service (same as finder chart)
        url = "http://archive.stsci.edu/cgi-bin/dss_search?"
        
        # Create SkyCoord for formatting
        coord = SkyCoord(ra=ra_center, dec=dec_center, unit='deg', frame='icrs')
        ra_str, dec_str = coord.to_string('hmsdms', sep=':').split()
        
        options = {
            'v': 'poss2ukstu_red',  # POSS2 UKSTU Red (good for southern sky)
            'r': ra_str,
            'd': dec_str,
            'e': 'J2000',
            'h': height_arcmin,
            'w': width_arcmin,
            'f': 'fits'
        }
        
        query = urlencode(options)
        full_url = url + query
        
        # Fetch FITS image
        print(f"  Downloading DSS image...")
        hdulist = fits.open(full_url, ignore_missing_simple=True)
        
        if len(hdulist) == 0 or hdulist[0].data is None:
            print("Warning: DSS returned empty or invalid data")
            return None, None
        
        image = hdulist[0].data
        
        # Check if we got an actual image (not an error page)
        if image.size == 0 or len(image.shape) != 2:
            print("Warning: DSS did not return valid image data")
            hdulist.close()
            return None, None
        
        # Normalize using sigma clipping (same as finder chart)
        bg = sigma_clip(image)
        vmin = bg.mean() - bg.std()
        vmax = bg.mean() + 5 * bg.std()
        
        # Normalize to 0-255
        img_normalized = np.clip((image - vmin) / (vmax - vmin) * 255, 0, 255).astype(np.uint8)
        
        # Convert to RGB (grayscale)
        img_rgb = np.stack([img_normalized, img_normalized, img_normalized], axis=-1)
        
        # Extent for imshow
        extent = [ra_max, ra_min, dec_min, dec_max]
        
        print(f"✓ DSS background fetched: {img_rgb.shape}")
        hdulist.close()
        
        return img_rgb, extent
        
    except Exception as e:
        print(f"Warning: Could not fetch DSS background: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def fetch_legacy_survey_background(ra_min, ra_max, dec_min, dec_max, pixscale=2.0):
    """
    Fetch background from Legacy Survey (with DSS fallback for large fields)
    DSS is now the primary method since it's faster and more reliable
    """
    # For simplicity, just use DSS directly
    # Legacy Survey timeouts were causing issues, DSS is better
    return fetch_dss_background(ra_min, ra_max, dec_min, dec_max)


# DECam chip geometry (62 CCDs in hexagonal pattern with 2 missing chips)
DECAM_CORNERS = np.array([
    [1652.0, -2994.2], [1652.0, -3521.1], [585.1, -3521.1],  # shape 1
    [585.1, -2994.2], [-583.4, -2991.8],  # Missing chip South
    [-583.4, -3521.6], [-1651.3, -3521.6], [-1651.3, -2991.8],  # shape 2
    [-2210.7, -2930.6], [-2210.7, -2400.3],  # shape 6
    [-2769.5, -2339.3], [-2769.5, -1808.5],  # shape 11
    [-3322.1, -1746.9], [-3322.1, -1217.0],  # shape 17
    [-3329.6, -1156.4], [-3329.6, -626.1],  # shape 23
    [-3887.0, -564.0], [-3887.0, -33.4],  # shape 30
    [-3886.2, 28.5], [-3886.2, 557.9],  # shape 37
    [-3328.0, 621.2], [-3328.0, 1150.2],  # shape 43
    [-3328.0, 1212.0], [-3328.0, 1741.0],  # shape 49
    [-2769.6, 1805.1], [-2769.6, 2333.2],  # shape 54
    [-2210.4, 2397.3], [-2210.4, 2925.0],  # shape 58
    [-1651.7, 2989.0], [-1651.7, 3516.3], [-583.1, 3516.3],  # shape 60
    [-583.1, 2989.0], [583.8, 2987.6],  # Missing chip North
    [583.8, 3517.3], [1652.8, 3517.3], [1652.8, 2987.6],  # shape 59
    [2211.8, 2926.8], [2211.8, 2396.0],  # shape 55
    [2770.8, 2335.2], [2770.8, 1803.6],  # shape 50
    [3330.1, 1743.0], [3330.1, 1212.0],  # shape 44
    [3329.7, 1151.8], [3329.7, 620.6],  # shape 38
    [3887.7, 558.8], [3887.7, 29.4],  # shape 31
    [3887.1, -32.9], [3887.1, -562.9],  # shape 24
    [3328.7, -626.1], [3328.7, -1155.1],  # shape 18
    [3328.0, -1217.6], [3328.0, -1745.7],  # shape 12
    [2769.3, -1810.1], [2769.3, -2336.9],  # shape 7
    [2210.3, -2401.9], [2210.3, -2928.9],  # shape 3
    [1652.0, -2994.2], [1652.0, -3521.1]
])

# Flip RA direction and smooth corners
DECAM_CORNERS[:, 0] = DECAM_CORNERS[:, 0] * -1
for i in range(DECAM_CORNERS.shape[0] - 1):
    if np.abs(DECAM_CORNERS[i, 1] - DECAM_CORNERS[i + 1, 1]) < 100:
        DECAM_CORNERS[i:i + 2, 1] = np.mean(DECAM_CORNERS[i:i + 2, 1])


# Color schemes for different filters (exposure time bins: [shortest, short, long, longest])
# Light → Dark = Short exposure → Long exposure
FILTER_COLORS = {
    'u': ['#a6a8cb', '#646ca5', '#4d5999', '#35478c'],  # Light to dark blue
    'g': ['#bedb39', '#96ca2d', '#45bf55', '#33691e'],  # Light to dark green
    'r': ['#ffceaf', '#ffad4f', '#ff8b48', '#ff6600'],  # Light to dark orange
    'i': ['#9575cd', '#b55ec2', '#9c27b0', '#36175e'],  # Light to dark purple
    'z': ['#747b7a', '#7a7a7b', '#696a6b', '#292a2b'],  # Light to dark gray
    'Y': ['#daa520', '#c5a01a', '#b8860b', '#9a7209'],  # Light to dark gold
    'N662': ['#ff4a3a', '#cd0402', '#703936', '#5a1e1f'],  # H-alpha: light to dark red
    'N673': ['#ff6b5a', '#dd2211', '#803837', '#6a2a2a'],
    'N708': ['#ff8c7a', '#ee3322', '#904848', '#7a3a3a'],
    'N964': ['#cd853f', '#a0522d', '#8b4513', '#6b3410'],
}

# Alpha (transparency) values for exposure bins
EXPOSURE_BIN_ALPHAS = [0.3, 0.5, 0.7, 0.9]  # Lighter for short, darker for long


def bin_observations_by_exposure(df: pd.DataFrame, num_bins: int = 4) -> pd.DataFrame:
    """
    Bin observations by exposure time for color-coded plotting
    
    Parameters:
    -----------
    df : pd.DataFrame
        Observations with 'exposure' column
    num_bins : int
        Number of exposure bins (default: 4)
    
    Returns:
    --------
    pd.DataFrame : DataFrame with added 'exposure_bin' column (0 to num_bins-1)
    """
    df = df.copy()
    
    # Check if all exposures are the same or very similar
    unique_exposures = df['exposure'].nunique()
    
    if unique_exposures == 1:
        # All observations have same exposure - put all in one bin
        df['exposure_bin'] = num_bins - 1  # Use darkest color
        return df
    
    elif unique_exposures < num_bins:
        # Fewer unique exposures than bins - assign each unique value to a bin
        sorted_unique = sorted(df['exposure'].unique())
        exposure_to_bin = {exp: i for i, exp in enumerate(sorted_unique)}
        df['exposure_bin'] = df['exposure'].map(exposure_to_bin)
        return df
    
    else:
        # Standard binning - create bins based on exposure time percentiles
        try:
            exposure_bins = pd.qcut(df['exposure'], q=num_bins, labels=False, duplicates='drop')
            df['exposure_bin'] = exposure_bins
        except ValueError:
            # If qcut fails (e.g., too many duplicates), use cut instead
            df['exposure_bin'] = pd.cut(df['exposure'], bins=num_bins, labels=False)
        
        return df


def create_multi_filter_coverage_map(
    filter_data_dict: Dict[str, pd.DataFrame],
    tiles_df: pd.DataFrame,
    output_path: Path,
    title: str = "DECam Multi-Filter Coverage",
    plot_by_exposure: bool = True,
    filter_alphas: Dict[str, float] = None,
    show_background: bool = True
) -> str:
    """
    Create DECam footprint coverage map with multiple filters overlaid
    
    Parameters:
    -----------
    filter_data_dict : dict
        Dictionary mapping filter names to observation DataFrames
    tiles_df : pd.DataFrame
        Tile grid with columns: tile_id, ra, dec, completion_pct, dithers_completed
    output_path : Path
        Path to save the plot
    title : str
        Plot title
    plot_by_exposure : bool
        If True, color-code by exposure time bins. If False, use solid colors.
    filter_alphas : dict
        Dictionary mapping filter names to alpha values (0-1). Default: 0.8 for all
    show_background : bool
        If True, fetch and display Legacy Survey background image
    
    Returns:
    --------
    str : Filename of saved plot
    """
    if filter_alphas is None:
        filter_alphas = {f: 0.8 for f in filter_data_dict.keys()}
    
    fig, ax = plt.subplots(figsize=(16, 16))
    ax.set_facecolor('#f5f5f5')  # Light gray background (fallback)
    
    # Calculate plot limits first (needed for background image)
    all_ra = []
    all_dec = []
    for obs_df in filter_data_dict.values():
        if len(obs_df) > 0:
            all_ra.extend(obs_df['ra'].values)
            all_dec.extend(obs_df['dec'].values)
    
    if len(all_ra) > 0:
        ra_min, ra_max = min(all_ra), max(all_ra)
        dec_min, dec_max = min(all_dec), max(all_dec)
        
        # Add padding
        ra_padding = (ra_max - ra_min) * 0.1
        dec_padding = (dec_max - dec_min) * 0.1
        ra_min -= ra_padding
        ra_max += ra_padding
        dec_min -= dec_padding
        dec_max += dec_padding
        
        # Fetch and display background image
        if show_background:
            try:
                bg_img, extent = fetch_legacy_survey_background(ra_min, ra_max, dec_min, dec_max, pixscale=2.0)
                if bg_img is not None and extent is not None:
                    # Plot background image BEFORE footprints (zorder=0)
                    ax.imshow(bg_img, extent=extent, aspect='auto', alpha=0.5, zorder=0, interpolation='bilinear')
                    ax.set_facecolor('black')  # Black background for sky
                    print("✓ Background image displayed")
                else:
                    print("Background image fetch returned None")
            except Exception as e:
                print(f"Exception while displaying background: {e}")
                import traceback
                traceback.print_exc()
    
    legend_elements = []
    exposure_legend_data = {}  # Store exposure bins for legend
    
    # Plot each filter separately with its color scheme
    for filter_name, obs_df in filter_data_dict.items():
        if len(obs_df) == 0:
            continue
        
        # Get color scheme and alpha for this filter
        colors = FILTER_COLORS.get(filter_name, ['#6f52f7', '#5a3fc7', '#4a2fb7', '#3a1fa7'])
        base_alpha = filter_alphas.get(filter_name, 0.8)
        
        if plot_by_exposure:
            # Bin observations by exposure time
            obs_df = bin_observations_by_exposure(obs_df, num_bins=len(colors))
            
            # Get actual exposure ranges for legend
            exposure_bins = []
            
            # Plot each exposure bin with increasing darkness
            for bin_idx in range(len(colors)):
                bin_data = obs_df[obs_df['exposure_bin'] == bin_idx]
                
                if len(bin_data) == 0:
                    continue
                
                # Store exposure range for legend
                exp_min = bin_data['exposure'].min()
                exp_max = bin_data['exposure'].max()
                exposure_bins.append((exp_min, exp_max, colors[bin_idx]))
                
                patches = []
                for idx, row in bin_data.iterrows():
                    corners = DECAM_CORNERS / 3600.  # Convert arcseconds to degrees
                    corners[:, 0] = row['ra'] + corners[:, 0] / np.cos(np.radians(row['dec']))
                    corners[:, 1] = row['dec'] + corners[:, 1]
                    patches.append(Polygon(corners, closed=True))
                
                if len(patches) == 0:
                    continue
                
                # Calculate alpha for this bin (scale with base_alpha)
                bin_alpha = EXPOSURE_BIN_ALPHAS[bin_idx] * base_alpha
                
                # Add glow effect
                glow_collection = PatchCollection(
                    [Polygon(p.get_xy(), closed=True) for p in patches],
                    alpha=bin_alpha * 0.4,
                    facecolor=colors[bin_idx],
                    edgecolors='none',
                    linewidths=0
                )
                ax.add_collection(glow_collection)
                
                # Main footprints
                main_collection = PatchCollection(
                    patches,
                    alpha=bin_alpha,
                    facecolor=colors[bin_idx],
                    edgecolors='#000033',
                    linewidths=0.8
                )
                ax.add_collection(main_collection)
            
            # Store for exposure legend
            exposure_legend_data[filter_name] = exposure_bins
            
            # Add to main legend
            legend_elements.append(
                Polygon([(0, 0)], closed=True, facecolor=colors[-1], 
                       edgecolor='#000033', linewidth=0.8, alpha=base_alpha,
                       label=f'{filter_name} ({len(obs_df)} obs)')
            )
        
        else:
            # Use single color for entire filter
            main_color = colors[-1]  # Use darkest color
            
            patches = []
            for idx, row in obs_df.iterrows():
                corners = DECAM_CORNERS / 3600.
                corners[:, 0] = row['ra'] + corners[:, 0] / np.cos(np.radians(row['dec']))
                corners[:, 1] = row['dec'] + corners[:, 1]
                patches.append(Polygon(corners, closed=True))
            
            # Add glow
            glow_collection = PatchCollection(
                [Polygon(p.get_xy(), closed=True) for p in patches],
                alpha=base_alpha * 0.3,
                facecolor=main_color,
                edgecolors='none'
            )
            ax.add_collection(glow_collection)
            
            # Main footprints
            main_collection = PatchCollection(
                patches,
                alpha=base_alpha,
                facecolor=main_color,
                edgecolors='#000033',
                linewidths=1.0
            )
            ax.add_collection(main_collection)
            
            legend_elements.append(
                Polygon([(0, 0)], closed=True, facecolor=main_color,
                       edgecolor='#000033', linewidth=1.0, alpha=base_alpha,
                       label=f'{filter_name} ({len(obs_df)} obs)')
            )
    
    # Overlay tile centers with completion info (NO COLORBAR)
    if tiles_df is not None and len(tiles_df) > 0:
        # Just plot markers without colorbar
        for _, row in tiles_df.iterrows():
            # Color based on completion
            if row['completion_pct'] >= 100:
                marker_color = 'darkgreen'
            elif row['completion_pct'] >= 75:
                marker_color = 'yellowgreen'
            elif row['completion_pct'] >= 50:
                marker_color = 'orange'
            elif row['completion_pct'] > 0:
                marker_color = 'orangered'
            else:
                marker_color = 'darkred'
            
            ax.scatter(
                row['ra'], row['dec'],
                s=500,
                c=marker_color,
                edgecolors='black',
                linewidth=2.5,
                alpha=1.0,
                zorder=100
            )
            
            # Add label
            if 'dithers_completed' in row and 'dithers_per_tile' in row:
                label = f"{row['dithers_completed']}/{row['dithers_per_tile']}"
            else:
                label = f"{row['completion_pct']:.0f}%"
            
            text_color = 'white' if row['completion_pct'] >= 80 else 'black'
            
            ax.text(
                row['ra'], row['dec'], label,
                ha='center', va='center',
                fontsize=9, weight='bold',
                color=text_color,
                bbox=dict(
                    boxstyle='round,pad=0.3',
                    facecolor='white',
                    edgecolor='black',
                    alpha=0.85,
                    linewidth=1.5
                ),
                zorder=101
            )
        
        # Add tile legend items
        legend_elements.extend([
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='darkgreen',
                   markersize=12,
                   label='Complete tiles (≥100%)',
                   markeredgecolor='black',
                   markeredgewidth=2),
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='darkred',
                   markersize=12,
                   label='Empty tiles (0%)',
                   markeredgecolor='black',
                   markeredgewidth=2)
        ])
    
    # Create main legend
    if legend_elements:
        ax.legend(
            handles=legend_elements,
            loc='upper left',
            fontsize=10,
            framealpha=0.95,
            edgecolor='black',
            fancybox=True,
            shadow=True
        )
    
    # Create exposure time legend (horizontal bars below title)
    if exposure_legend_data:
        legend_text = "Exposure Time Legend:\n"
        for filter_name, bins in exposure_legend_data.items():
            bin_strs = [f"{int(exp_min)}-{int(exp_max)}s" for exp_min, exp_max, _ in bins]
            legend_text += f"{filter_name}: " + " → ".join(bin_strs) + " (light → dark)\n"
        
        # Add as text box in upper right
        ax.text(
            0.99, 0.99, legend_text.strip(),
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, edgecolor='black', linewidth=1.5),
            family='monospace'
        )
    
    # Set plot limits
    all_ra = []
    all_dec = []
    for obs_df in filter_data_dict.values():
        if len(obs_df) > 0:
            all_ra.extend(obs_df['ra'].values)
            all_dec.extend(obs_df['dec'].values)
    
    if len(all_ra) > 0:
        delta_x = np.abs(max(all_ra) - min(all_ra) + 2 * 1.5)
        delta_y = np.abs(max(all_dec) - min(all_dec) + 2 * 1.5)
        delta_xy = np.max([delta_x, delta_y])
        
        plot_xrange = [
            np.mean([min(all_ra), max(all_ra)]) +
            delta_xy / (2 * np.cos(np.radians(np.mean(all_dec)))) * x
            for x in [1, -1]
        ]
        plot_yrange = [
            np.mean([min(all_dec), max(all_dec)]) + delta_xy / 2 * y
            for y in [-1, 1]
        ]
        
        ax.set_xlim(plot_xrange)
        ax.set_ylim(plot_yrange)
    
    ax.set_xlabel('R.A. (deg)', fontsize=15, weight='bold')
    ax.set_ylabel('Dec (deg)', fontsize=15, weight='bold')
    ax.tick_params(labelsize=12)
    ax.set_title(title, fontsize=16, weight='bold', pad=20)
    ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.5)
    
    # Save plot
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    return output_path.name
    """
    Create DECam footprint coverage map with multiple filters overlaid
    
    Parameters:
    -----------
    filter_data_dict : dict
        Dictionary mapping filter names to observation DataFrames
        Each DataFrame should have columns: ra, dec, exposure, filter_short
    tiles_df : pd.DataFrame
        Tile grid with columns: tile_id, ra, dec, completion_pct, dithers_completed
    output_path : Path
        Path to save the plot
    title : str
        Plot title
    plot_by_exposure : bool
        If True, color-code by exposure time bins. If False, use solid colors.
    
    Returns:
    --------
    str : Filename of saved plot
    """
    fig, ax = plt.subplots(figsize=(16, 16))
    ax.set_facecolor('#f5f5f5')  # Light gray background
    
    legend_elements = []
    
    # Plot each filter separately with its color scheme
    for filter_name, obs_df in filter_data_dict.items():
        if len(obs_df) == 0:
            continue
        
        # Get color scheme for this filter
        colors = FILTER_COLORS.get(filter_name, ['#6f52f7', '#5a3fc7', '#4a2fb7', '#3a1fa7'])
        
        if plot_by_exposure:
            # Bin observations by exposure time
            obs_df = bin_observations_by_exposure(obs_df, num_bins=len(colors))
            
            # Plot each exposure bin with increasing darkness
            for bin_idx in range(len(colors)):
                bin_data = obs_df[obs_df['exposure_bin'] == bin_idx]
                
                if len(bin_data) == 0:
                    continue
                
                patches = []
                for idx, row in bin_data.iterrows():
                    corners = DECAM_CORNERS / 3600.  # Convert arcseconds to degrees
                    corners[:, 0] = row['ra'] + corners[:, 0] / np.cos(np.radians(row['dec']))
                    corners[:, 1] = row['dec'] + corners[:, 1]
                    patches.append(Polygon(corners, closed=True))
                
                if len(patches) == 0:
                    continue
                
                # Add glow effect
                glow_collection = PatchCollection(
                    [Polygon(p.get_xy(), closed=True) for p in patches],
                    alpha=EXPOSURE_BIN_ALPHAS[bin_idx] * 0.4,
                    facecolor=colors[bin_idx],
                    edgecolors='none',
                    linewidths=0
                )
                ax.add_collection(glow_collection)
                
                # Main footprints
                main_collection = PatchCollection(
                    patches,
                    alpha=EXPOSURE_BIN_ALPHAS[bin_idx],
                    facecolor=colors[bin_idx],
                    edgecolors='#000033',
                    linewidths=0.8
                )
                ax.add_collection(main_collection)
                
                # Add to legend (only darkest bin for each filter)
                if bin_idx == len(colors) - 1:
                    legend_elements.append(
                        Polygon([(0, 0)], closed=True, facecolor=colors[bin_idx], 
                               edgecolor='#000033', linewidth=0.8, alpha=0.9,
                               label=f'{filter_name} ({len(obs_df)} obs)')
                    )
        
        else:
            # Use single color for entire filter
            main_color = colors[-1]  # Use darkest color
            
            patches = []
            for idx, row in obs_df.iterrows():
                corners = DECAM_CORNERS / 3600.
                corners[:, 0] = row['ra'] + corners[:, 0] / np.cos(np.radians(row['dec']))
                corners[:, 1] = row['dec'] + corners[:, 1]
                patches.append(Polygon(corners, closed=True))
            
            # Add glow
            glow_collection = PatchCollection(
                [Polygon(p.get_xy(), closed=True) for p in patches],
                alpha=0.3,
                facecolor=main_color,
                edgecolors='none'
            )
            ax.add_collection(glow_collection)
            
            # Main footprints
            main_collection = PatchCollection(
                patches,
                alpha=0.7,
                facecolor=main_color,
                edgecolors='#000033',
                linewidths=1.0
            )
            ax.add_collection(main_collection)
            
            legend_elements.append(
                Polygon([(0, 0)], closed=True, facecolor=main_color,
                       edgecolor='#000033', linewidth=1.0, alpha=0.7,
                       label=f'{filter_name} ({len(obs_df)} obs)')
            )
    
    # Overlay tile centers with completion info
    if tiles_df is not None and len(tiles_df) > 0:
        scatter = ax.scatter(
            tiles_df['ra'],
            tiles_df['dec'],
            c=tiles_df['completion_pct'],
            s=500,
            cmap='RdYlGn',
            vmin=0,
            vmax=100,
            edgecolors='black',
            linewidth=2.5,
            alpha=1.0,
            zorder=100
        )
        
        # Add labels showing completion
        for _, row in tiles_df.iterrows():
            if 'dithers_completed' in row and 'dithers_per_tile' in row:
                label = f"{row['dithers_completed']}/{row['dithers_per_tile']}"
            else:
                label = f"{row['completion_pct']:.0f}%"
            
            # Determine text color
            text_color = 'white' if row['completion_pct'] >= 80 else 'black'
            
            ax.text(
                row['ra'], row['dec'], label,
                ha='center', va='center',
                fontsize=9, weight='bold',
                color=text_color,
                bbox=dict(
                    boxstyle='round,pad=0.3',
                    facecolor='white',
                    edgecolor='black',
                    alpha=0.85,
                    linewidth=1.5
                ),
                zorder=101
            )
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, label='Completion (%)', pad=0.02, shrink=0.8)
        cbar.ax.tick_params(labelsize=11)
        
        # Add tile legend items
        legend_elements.extend([
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='darkgreen',
                   markersize=12,
                   label='Complete tiles (≥100%)',
                   markeredgecolor='black',
                   markeredgewidth=2),
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='darkred',
                   markersize=12,
                   label='Empty tiles (0%)',
                   markeredgecolor='black',
                   markeredgewidth=2)
        ])
    
    # Create legend
    if legend_elements:
        ax.legend(
            handles=legend_elements,
            loc='upper left',
            fontsize=10,
            framealpha=0.95,
            edgecolor='black',
            fancybox=True,
            shadow=True
        )
    
    # Set plot limits based on all observations
    all_ra = []
    all_dec = []
    for obs_df in filter_data_dict.values():
        if len(obs_df) > 0:
            all_ra.extend(obs_df['ra'].values)
            all_dec.extend(obs_df['dec'].values)
    
    if len(all_ra) > 0:
        delta_x = np.abs(max(all_ra) - min(all_ra) + 2 * 1.5)
        delta_y = np.abs(max(all_dec) - min(all_dec) + 2 * 1.5)
        delta_xy = np.max([delta_x, delta_y])
        
        plot_xrange = [
            np.mean([min(all_ra), max(all_ra)]) +
            delta_xy / (2 * np.cos(np.radians(np.mean(all_dec)))) * x
            for x in [1, -1]
        ]
        plot_yrange = [
            np.mean([min(all_dec), max(all_dec)]) + delta_xy / 2 * y
            for y in [-1, 1]
        ]
        
        ax.set_xlim(plot_xrange)
        ax.set_ylim(plot_yrange)
    
    ax.set_xlabel('R.A. (deg)', fontsize=15, weight='bold')
    ax.set_ylabel('Dec (deg)', fontsize=15, weight='bold')
    ax.tick_params(labelsize=12)
    ax.set_title(title, fontsize=16, weight='bold', pad=20)
    ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.5)
    
    # Save plot
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    return output_path.name


def create_coverage_map(
    observations_df: pd.DataFrame,
    tiles_df: pd.DataFrame,
    output_path: Path,
    title: str = "DECam Survey Coverage",
    target_depth_hours: float = 2.0,
    dithers_per_tile: int = 12,
    plot_by_exposure: bool = True,
    show_background: bool = True
) -> str:
    """
    Create DECam footprint coverage map (single filter version)
    
    This is a wrapper around create_multi_filter_coverage_map for single-filter use
    """
    # Determine filter name
    if 'filter_short' in observations_df.columns:
        filter_name = observations_df['filter_short'].iloc[0]
    else:
        filter_name = 'unknown'
    
    # Create filter dict
    filter_data_dict = {filter_name: observations_df}
    
    # Update title
    full_title = f'{title}\nTarget: {dithers_per_tile} dithers = {target_depth_hours}h per tile'
    
    # Add dithers_per_tile to tiles_df if not present
    if 'dithers_per_tile' not in tiles_df.columns:
        tiles_df = tiles_df.copy()
        tiles_df['dithers_per_tile'] = dithers_per_tile
    
    return create_multi_filter_coverage_map(
        filter_data_dict=filter_data_dict,
        tiles_df=tiles_df,
        output_path=output_path,
        title=full_title,
        plot_by_exposure=plot_by_exposure,
        show_background=show_background
    )