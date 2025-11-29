"""
Example script showing how to use the tile-based background system
"""

import pandas as pd
import sys
sys.path.insert(0, '/mnt/user-data/outputs')
from plotting_tiles import plot_coverage_with_tiles

# Example 1: Create sample data for testing
print("Creating sample observation data...")

# Simulate some DECam observations
observations = []
for ra in range(68, 75, 2):
    for dec in range(-56, -52, 2):
        for filt in ['g', 'r', 'i']:
            observations.append({
                'ra': ra + 0.5,
                'dec': dec + 0.5,
                'filter': filt,
                'exptime': 700
            })

df = pd.DataFrame(observations)
print(f"Created {len(df)} simulated observations")
print(f"Filters: {df['filter'].unique()}")
print(f"RA range: {df['ra'].min():.1f} to {df['ra'].max():.1f}")
print(f"Dec range: {df['dec'].min():.1f} to {df['dec'].max():.1f}")

# Example 2: Plot with background tiles
print("\n" + "="*60)
print("Plotting coverage map with tiled background...")
print("="*60)

plot_coverage_with_tiles(
    df=df,
    target_name="Example Field (Simulated Data)",
    filters=['g', 'r', 'i'],
    output_file='test_coverage_tiles.png',
    layer='ls-dr9',
    show_background=True,
    tile_alpha=0.5  # 50% transparency for background
)

print("\n✓ Done! Check test_coverage_tiles.png")

# Example 3: Plot without background (faster)
print("\n" + "="*60)
print("Plotting coverage map WITHOUT background...")
print("="*60)

plot_coverage_with_tiles(
    df=df,
    target_name="Example Field (No Background)",
    filters=['g', 'r', 'i'],
    output_file='test_coverage_no_bg.png',
    show_background=False
)

print("\n✓ Done! Check test_coverage_no_bg.png")
