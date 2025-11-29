"""
DECam Survey Coverage Analysis - Core Analysis Module

This module contains all the analysis logic for processing DECam survey data:
- CSV parsing and filtering
- Tile detection via MeanShift clustering
- Spatial matching with KD-trees
- Depth calculations and statistics
- Results generation
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple
from sklearn.cluster import MeanShift
from scipy.spatial import cKDTree
import warnings

# Import plotting utilities
from app.utils.plotting import create_coverage_map

warnings.filterwarnings('ignore')


# Standard DECam filter mapping
FILTER_MAPPING = {
    'u DECam c0006 3500.0 1000.0': 'u',
    'g DECam SDSS c0001 4720.0 1520.0': 'g',
    'r DECam SDSS c0002 6415.0 1480.0': 'r',
    'i DECam SDSS c0003 7835.0 1470.0': 'i',
    'z DECam SDSS c0004 9260.0 1520.0': 'z',
    'Y DECam c0005 9890.0 1320.0': 'Y',
    'N662 DECam c0009 6620.0 172.0': 'N662',
    'N673 DECam c0010 6730.0 94.0': 'N673',
    'N708 DECam c0011 7080.0 94.0': 'N708',
    'N964 DECam c0012 9645.0 94.0': 'N964',
}

# Color schemes for different filters (for future multi-filter plots)
FILTER_COLORS = {
    'u': '#4d5999',
    'g': '#45bf55',
    'r': '#ff8b48',
    'i': '#9c27b0',
    'z': '#696a6b',
    'Y': '#b8860b',
    'N662': '#ff4a3a',
    'N673': '#ff6b5a',
    'N708': '#ff8c7a',
    'N964': '#8b4513',
}


def standardize_filter_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize filter names from full specifications to short names
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'filter' column
    
    Returns:
    --------
    pd.DataFrame : DataFrame with added 'filter_short' column
    """
    df = df.copy()
    
    # Map full filter specs to short names
    df['filter_short'] = df['filter'].map(FILTER_MAPPING)
    
    # For any unmapped filters, try to extract the first word
    unmapped = df['filter_short'].isna()
    if unmapped.any():
        df.loc[unmapped, 'filter_short'] = df.loc[unmapped, 'filter'].str.split().str[0]
    
    return df


def get_available_filters(df: pd.DataFrame) -> Dict[str, int]:
    """
    Get list of available filters and their observation counts
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'filter_short' column
    
    Returns:
    --------
    dict : Dictionary mapping filter names to observation counts
    """
    filter_counts = df['filter_short'].value_counts().to_dict()
    return filter_counts


def get_available_programs(df: pd.DataFrame) -> Dict[str, int]:
    """
    Get list of available programs (PI + PropID) and their observation counts
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'dtpi' and 'dtpropid' columns
    
    Returns:
    --------
    dict : Dictionary mapping program IDs to observation counts
    """
    if 'dtpi' in df.columns and 'dtpropid' in df.columns:
        # Combine PI and PropID
        df['program_id'] = df['dtpi'].astype(str) + ' ' + df['dtpropid'].astype(str)
        program_counts = df['program_id'].value_counts().to_dict()
        return program_counts
    return {}


def get_csv_metadata(csv_path: str) -> Dict[str, Any]:
    """
    Extract metadata from CSV without full analysis
    
    Returns information about:
    - Available filters
    - Available programs  
    - Exposure time distribution PER FILTER
    - Total observations
    
    Parameters:
    -----------
    csv_path : str
        Path to CSV file
    
    Returns:
    --------
    dict : Metadata about the CSV contents
    """
    # Load CSV
    df = pd.read_csv(csv_path, low_memory=False)
    
    # Standardize column names
    if 'ifilter' in df.columns:
        df.rename(columns={'ifilter': 'filter'}, inplace=True)
    if 'pi' in df.columns:
        df.rename(columns={'pi': 'dtpi'}, inplace=True)
    if 'prop_id' in df.columns:
        df.rename(columns={'prop_id': 'dtpropid'}, inplace=True)
    
    # Filter for image products only
    if 'prod_type' in df.columns:
        df = df[df['prod_type'] == 'image'].copy()
    
    # Standardize filter names
    df = standardize_filter_names(df)
    
    # Get exposure distributions per filter
    exposure_distributions = {}
    for filter_name in df['filter_short'].unique():
        filter_df = df[df['filter_short'] == filter_name]
        exp_counts = filter_df['exposure'].value_counts().sort_index().to_dict()
        # Convert keys to int for JSON serialization
        exposure_distributions[filter_name] = {int(k): int(v) for k, v in exp_counts.items()}
    
    # Get metadata
    metadata = {
        'total_observations': len(df),
        'available_filters': get_available_filters(df),
        'available_programs': get_available_programs(df),
        'exposure_distributions': exposure_distributions,
        'ra_range': [float(df['ra'].min()), float(df['ra'].max())],
        'dec_range': [float(df['dec'].min()), float(df['dec'].max())],
    }
    
    return metadata
def analyze_survey(csv_path: str, params: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """
    Main analysis pipeline for DECam survey data
    
    Parameters:
    -----------
    csv_path : str
        Path to uploaded CSV file from NOIRLab archive
    params : dict
        Analysis parameters including:
        - target_depth_hours: Target depth per tile (hours)
        - dithers_per_tile: Expected number of dithers
        - exposure_per_dither: Exposure time per dither (seconds)
        - clustering_bandwidth: Spatial clustering radius (degrees)
        - filter_name: Filter to analyze (empty = auto-detect/all)
        - program_id: Program ID to analyze (empty = all)
    output_dir : Path
        Directory to save output files
    
    Returns:
    --------
    dict : Analysis results including statistics and output file paths
    """
    
    # Extract parameters
    target_depth_hours = params['target_depth_hours']
    dithers_per_tile = params['dithers_per_tile']
    exposure_per_dither = params['exposure_per_dither']
    clustering_bandwidth = params['clustering_bandwidth']
    filter_name = params.get('filter_name', '')
    program_id = params.get('program_id', '')
    
    # Step 1: Load and parse CSV with filters
    print(f"Loading CSV file: {csv_path}")
    df = load_and_filter_csv(
        csv_path, 
        exposure_per_dither,
        filter_name=filter_name,
        program_id=program_id
    )
    
    if len(df) == 0:
        raise ValueError("No valid observations found in CSV file")
    
    # Step 2: Detect tiles via clustering
    print(f"Detecting tiles with bandwidth={clustering_bandwidth}°")
    master_tiles = detect_tiles(df, clustering_bandwidth)
    
    # Step 3: Match observations to tiles
    print(f"Matching {len(df)} observations to {len(master_tiles)} tiles")
    df_matched = match_to_tiles(df, master_tiles, matching_radius=1.0)
    
    # Step 4: Calculate depth statistics
    print("Calculating depth statistics")
    final_grid = calculate_depth_statistics(
        master_tiles, 
        df_matched, 
        target_depth_hours,
        dithers_per_tile,
        exposure_per_dither
    )
    
    # Step 5: Generate summary statistics
    summary = generate_summary_statistics(final_grid, target_depth_hours)
    
    # Step 6: Export results
    print("Exporting results")
    output_files = export_results(final_grid, df, output_dir, params)
    
    # Combine results
    results = {
        **summary,
        'output_files': output_files,
        'n_tiles': len(master_tiles),
        'n_observations': len(df)
    }
    
    return results


def load_and_filter_csv(
    csv_path: str, 
    expected_exposure: int, 
    tolerance: int = 50,
    filter_name: str = '',
    program_id: str = ''
) -> pd.DataFrame:
    """
    Load CSV and filter for science observations
    
    Filters:
    - Non-image products (dqmask, wtmap)
    - Exposures significantly different from expected (if expected_exposure > 0)
    - Specific filter (if filter_name provided)
    - Specific program (if program_id provided)
    
    Parameters:
    -----------
    csv_path : str
        Path to CSV file
    expected_exposure : int
        Expected exposure time (0 = auto-detect most common)
    tolerance : int
        Tolerance for exposure matching
    filter_name : str
        Filter to analyze (empty = all filters)
    program_id : str
        Program ID to analyze (empty = all programs)
    
    Returns:
    --------
    pd.DataFrame : Filtered science observations
    """
    # Load CSV
    df = pd.read_csv(csv_path, low_memory=False)
    
    # Standardize column names
    if 'ifilter' in df.columns:
        df.rename(columns={'ifilter': 'filter'}, inplace=True)
    if 'pi' in df.columns:
        df.rename(columns={'pi': 'dtpi'}, inplace=True)
    if 'prop_id' in df.columns:
        df.rename(columns={'prop_id': 'dtpropid'}, inplace=True)
    
    # Filter for image products only
    if 'prod_type' in df.columns:
        df = df[df['prod_type'] == 'image'].copy()
    
    # Standardize filter names
    df = standardize_filter_names(df)
    
    # Filter by specific filter if requested
    if filter_name and filter_name != 'all':
        df = df[df['filter_short'] == filter_name].copy()
        print(f"Filtered for {filter_name}: {len(df)} observations")
    
    # Filter by program if requested
    if program_id and program_id != 'all':
        if 'dtpi' in df.columns and 'dtpropid' in df.columns:
            df['program_id'] = df['dtpi'].astype(str) + ' ' + df['dtpropid'].astype(str)
            df = df[df['program_id'] == program_id].copy()
            print(f"Filtered for program {program_id}: {len(df)} observations")
    
    # Handle exposure filtering
    if expected_exposure == 0:
        # Plot all exposures - no filtering
        print(f"Plotting all exposures for {filter_name if filter_name else 'all filters'}")
        print(f"  Exposure range: {df['exposure'].min():.0f}s to {df['exposure'].max():.0f}s")
        # Don't filter by exposure at all
    elif expected_exposure > 0:
        # Filter for specific exposure time
        original_count = len(df)
        df_filtered = df[np.abs(df['exposure'] - expected_exposure) <= tolerance].copy()
        
        # If filtering removes ALL observations, warn and suggest alternatives
        if len(df_filtered) == 0:
            print(f"⚠️  WARNING: No observations match {expected_exposure}s ± {tolerance}s")
            
            # Show available exposure times
            exp_values = sorted(df['exposure'].unique())
            print(f"   Available exposures for {filter_name}: {[int(x) for x in exp_values[:10]]}")
            
            # Suggest most common exposure
            most_common = df['exposure'].mode()[0]
            print(f"   💡 Suggestion: Try {int(most_common)}s (most common)")
            print(f"   Or check 'Plot all exposures' to see all observations")
            
            # For interactive analysis, we'll return empty rather than crash
            # This allows the user to see the error message and adjust
            raise ValueError(
                f"No {filter_name} observations found with exposure={expected_exposure}s. "
                f"Available: {[int(x) for x in exp_values[:5]]}... "
                f"Try {int(most_common)}s or enable 'Plot all exposures'"
            )
        else:
            filtered_count = len(df_filtered)
            if filtered_count < original_count:
                print(f"Exposure filter: kept {filtered_count}/{original_count} obs near {expected_exposure}s")
            df = df_filtered
    
    # Ensure required columns exist
    required_cols = ['ra', 'dec', 'exposure', 'filter']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    return df


def detect_tiles(df: pd.DataFrame, bandwidth: float) -> pd.DataFrame:
    """
    Detect survey tiles using MeanShift clustering
    
    Parameters:
    -----------
    df : pd.DataFrame
        Observations with 'ra' and 'dec' columns
    bandwidth : float
        Clustering radius in degrees (0.5° groups dithered observations)
    
    Returns:
    --------
    pd.DataFrame : Tile grid with columns ['tile_id', 'ra', 'dec']
    """
    # Extract coordinates
    coords = df[['ra', 'dec']].values
    
    # Apply MeanShift clustering
    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
    ms.fit(coords)
    
    # Create tile grid from cluster centers
    tiles = pd.DataFrame(ms.cluster_centers_, columns=['ra', 'dec'])
    tiles['tile_id'] = [f'Tile_{i+1:03d}' for i in range(len(tiles))]
    
    return tiles


def match_to_tiles(df: pd.DataFrame, tiles: pd.DataFrame, matching_radius: float = 1.0) -> pd.DataFrame:
    """
    Match observations to nearest tile using KD-tree
    
    Parameters:
    -----------
    df : pd.DataFrame
        Observations to match
    tiles : pd.DataFrame
        Tile grid
    matching_radius : float
        Maximum matching distance in degrees
    
    Returns:
    --------
    pd.DataFrame : Observations with added 'matched_tile_id' column
    """
    # Build KD-tree for efficient spatial matching
    tree = cKDTree(tiles[['ra', 'dec']].values)
    
    # Find nearest tile for each observation
    obs_coords = df[['ra', 'dec']].values
    distances, indices = tree.query(obs_coords)
    
    # Only assign if within matching radius
    valid_mask = distances < matching_radius
    
    df = df.copy()
    df['matched_tile_id'] = np.nan
    df['distance_to_tile'] = distances
    df.loc[valid_mask, 'matched_tile_id'] = tiles.iloc[indices[valid_mask]]['tile_id'].values
    
    return df


def calculate_depth_statistics(
    tiles: pd.DataFrame,
    df_matched: pd.DataFrame,
    target_depth_hours: float,
    dithers_per_tile: int,
    exposure_per_dither: int
) -> pd.DataFrame:
    """
    Calculate depth statistics for each tile
    
    Returns:
    --------
    pd.DataFrame : Tile grid with depth statistics
    """
    # Aggregate observations by tile
    stats = df_matched.groupby('matched_tile_id').agg(
        n_exposures=('exposure', 'count'),
        total_exposure_sec=('exposure', 'sum'),
        mean_seeing=('seeing', lambda x: pd.to_numeric(x, errors='coerce').mean()) if 'seeing' in df_matched.columns else ('exposure', lambda x: np.nan),
        median_airmass=('airmass', lambda x: pd.to_numeric(x, errors='coerce').median()) if 'airmass' in df_matched.columns else ('exposure', lambda x: np.nan)
    ).reset_index()
    
    # Merge with tile grid
    final_grid = pd.merge(
        tiles,
        stats,
        left_on='tile_id',
        right_on='matched_tile_id',
        how='left'
    )
    
    # Clean up
    final_grid.drop(columns=['matched_tile_id'], inplace=True, errors='ignore')
    
    # Fill missing values (tiles with no coverage)
    final_grid['n_exposures'] = final_grid['n_exposures'].fillna(0).astype(int)
    final_grid['total_exposure_sec'] = final_grid['total_exposure_sec'].fillna(0)
    
    # Calculate derived quantities
    final_grid['depth_hours'] = final_grid['total_exposure_sec'] / 3600.0
    final_grid['completion_pct'] = (final_grid['depth_hours'] / target_depth_hours) * 100
    final_grid['remaining_hours'] = np.maximum(0, target_depth_hours - final_grid['depth_hours'])
    final_grid['dithers_completed'] = final_grid['n_exposures'].astype(int)
    final_grid['dithers_needed'] = np.maximum(0, dithers_per_tile - final_grid['dithers_completed']).astype(int)
    
    # Assign status categories
    def get_status(pct):
        if pct >= 100: return 'Complete'
        if pct >= 75: return '75-99%'
        if pct >= 50: return '50-74%'
        if pct >= 25: return '25-49%'
        if pct > 0: return '1-24%'
        return 'Empty'
    
    final_grid['status'] = final_grid['completion_pct'].apply(get_status)
    
    return final_grid


def generate_summary_statistics(final_grid: pd.DataFrame, target_depth_hours: float) -> Dict[str, Any]:
    """
    Generate summary statistics for the survey
    
    Returns:
    --------
    dict : Summary statistics
    """
    status_counts = final_grid['status'].value_counts().to_dict()
    
    summary = {
        'total_tiles': len(final_grid),
        'tiles_with_data': int((final_grid['n_exposures'] > 0).sum()),
        'complete_tiles': int((final_grid['completion_pct'] >= 100).sum()),
        'mean_depth_hours': float(final_grid['depth_hours'].mean()),
        'median_depth_hours': float(final_grid['depth_hours'].median()),
        'total_hours': float(final_grid['depth_hours'].sum()),
        'total_dithers_completed': int(final_grid['dithers_completed'].sum()),
        'total_dithers_needed': int(final_grid['dithers_needed'].sum()),
        'status_distribution': status_counts
    }
    
    return summary


def export_results(
    final_grid: pd.DataFrame, 
    df_observations: pd.DataFrame,
    output_dir: Path,
    params: Dict[str, Any]
) -> Dict[str, str]:
    """
    Export analysis results to files including plots
    
    Parameters:
    -----------
    final_grid : pd.DataFrame
        Tile grid with statistics
    df_observations : pd.DataFrame
        Original observations dataframe
    output_dir : Path
        Directory to save outputs
    params : dict
        Analysis parameters for plot titles
    
    Returns:
    --------
    dict : Paths to generated files
    """
    output_files = {}
    
    # Export full tile grid
    full_results_path = output_dir / 'tile_depth_statistics.csv'
    final_grid.to_csv(full_results_path, index=False)
    output_files['full_results'] = 'tile_depth_statistics.csv'
    
    # Export filtered observations CSV (all columns from original data)
    obs_export_path = output_dir / 'filtered_observations.csv'
    df_observations.to_csv(obs_export_path, index=False)
    output_files['filtered_observations'] = 'filtered_observations.csv'
    
    # Export incomplete tiles only
    incomplete = final_grid[final_grid['completion_pct'] < 100]
    if len(incomplete) > 0:
        incomplete_path = output_dir / 'incomplete_tiles.csv'
        incomplete.to_csv(incomplete_path, index=False)
        output_files['incomplete_tiles'] = 'incomplete_tiles.csv'
    
    # Generate coverage map plot
    try:
        print("Generating DECam footprint coverage map...")
        coverage_plot_path = output_dir / 'coverage_map.png'
        plot_filename = create_coverage_map(
            observations_df=df_observations,
            tiles_df=final_grid,
            output_path=coverage_plot_path,
            title="DECam Survey Coverage",
            target_depth_hours=params['target_depth_hours'],
            dithers_per_tile=params['dithers_per_tile'],
            plot_by_exposure=True,  # Enable exposure-based color binning
            show_background=True  # Enable background image
        )
        output_files['coverage_map'] = plot_filename
        print(f"✓ Coverage map saved: {plot_filename}")
    except Exception as e:
        print(f"Warning: Could not generate coverage map: {e}")
        import traceback
        traceback.print_exc()
    
    return output_files