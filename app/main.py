"""
DECam Survey Coverage Analysis Tool - Main FastAPI Application
Author: [Your Name]
Description: Web-based tool for analyzing DECam survey observations
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
import uvicorn
import os
from pathlib import Path

# Import our analysis module
from app.analysis import analyze_survey, get_csv_metadata

# Initialize FastAPI app
app = FastAPI(
    title="DECam Survey Coverage Analysis Tool",
    description="Analyze DECam survey observations from NOIRLab Archive data",
    version="1.0.0"
)

# Get the directory where this file is located
BASE_DIR = Path(__file__).resolve().parent

# Setup static files and templates
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Create temporary directories for uploads and outputs (in project root)
UPLOAD_DIR = BASE_DIR.parent / "uploads"
OUTPUT_DIR = BASE_DIR.parent / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """
    Home page with upload form
    """
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/metadata")
async def get_metadata(csv_file: UploadFile = File(...)):
    """
    Extract metadata from CSV file (filters, programs, etc.)
    without running full analysis
    """
    try:
        # Validate file type
        if not csv_file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="File must be a CSV")
        
        # Save uploaded file temporarily
        upload_path = UPLOAD_DIR / csv_file.filename
        with open(upload_path, "wb") as f:
            content = await csv_file.read()
            f.write(content)
        
        # Get metadata
        metadata = get_csv_metadata(str(upload_path))
        
        # Clean up uploaded file
        upload_path.unlink()
        
        return JSONResponse(content={
            "status": "success",
            "metadata": metadata
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Metadata extraction failed: {str(e)}")


@app.post("/analyze")
async def analyze_endpoint(
    request: Request,
    csv_file: UploadFile = File(..., description="NOIRLab CSV file"),
    target_depth_hours: float = Form(2.0, description="Target depth in hours per tile"),
    dithers_per_tile: int = Form(12, description="Number of dithers per tile"),
    exposure_per_dither: int = Form(600, description="Exposure time per dither (seconds)"),
    clustering_bandwidth: float = Form(0.5, description="Clustering bandwidth (degrees)"),
    filter_name: str = Form("all", description="Filter to analyze"),
    program_id: str = Form("all", description="Program ID to analyze")
):
    """
    Main analysis endpoint
    
    Accepts:
    - CSV file from NOIRLab archive
    - Analysis parameters
    
    Returns:
    - JSON with results summary
    - Links to downloadable outputs (plots, CSV statistics)
    """
    
    try:
        # Validate file type
        if not csv_file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="File must be a CSV")
        
        # Save uploaded file temporarily
        upload_path = UPLOAD_DIR / csv_file.filename
        with open(upload_path, "wb") as f:
            content = await csv_file.read()
            f.write(content)
        
        # Prepare analysis parameters
        params = {
            'target_depth_hours': target_depth_hours,
            'dithers_per_tile': dithers_per_tile,
            'exposure_per_dither': exposure_per_dither,
            'clustering_bandwidth': clustering_bandwidth,
            'filter_name': filter_name if filter_name != 'all' else '',
            'program_id': program_id if program_id != 'all' else ''
        }
        
        # Run analysis
        results = analyze_survey(str(upload_path), params, OUTPUT_DIR)
        
        # Clean up uploaded file
        upload_path.unlink()
        
        return JSONResponse(content={
            "status": "success",
            "message": "Analysis complete",
            "results": results
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/download/{filename}")
async def download_file(filename: str):
    """
    Download generated output files (plots, CSV results)
    """
    file_path = OUTPUT_DIR / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(
        path=file_path,
        filename=filename,
        media_type='application/octet-stream'
    )


@app.post("/analyze_interactive")
async def analyze_interactive(
    request: Request,
    csv_file: UploadFile = File(...),
    clustering_bandwidth: float = Form(0.5),
    filter_configs: str = Form(...)
):
    """
    Interactive analysis endpoint that returns results with embedded plot data
    
    Supports multi-filter analysis with proper color-coded overlays
    """
    import json
    import base64
    
    try:
        # Parse filter configurations
        filter_configs_dict = json.loads(filter_configs)
        
        if not filter_configs_dict:
            raise HTTPException(status_code=400, detail="No filters selected")
        
        # Save uploaded file temporarily
        upload_path = UPLOAD_DIR / csv_file.filename
        with open(upload_path, "wb") as f:
            content = await csv_file.read()
            f.write(content)
        
        # Import analysis functions
        from app.analysis import load_and_filter_csv, detect_tiles, match_to_tiles, calculate_depth_statistics
        from app.utils.plotting import create_multi_filter_coverage_map
        import pandas as pd
        
        # Load and analyze data for each filter
        filter_data = {}
        filter_alphas = {}
        all_tiles = []
        combined_stats = {
            'n_tiles': 0,
            'complete_tiles': 0,
            'tiles_with_data': 0,
            'total_hours': 0,
            'total_dithers_completed': 0,
            'mean_depth_hours': 0
        }
        
        for filter_name, config in filter_configs_dict.items():
            # Determine exposure filtering
            exposure_value = config['exposure'] if not config.get('plot_all', True) else 0
            
            # Load observations for this filter
            df = load_and_filter_csv(
                str(upload_path),
                exposure_value,  # 0 = all exposures
                filter_name=filter_name
            )
            
            if len(df) == 0:
                continue
            
            # Store for plotting
            filter_data[filter_name] = df
            filter_alphas[filter_name] = config.get('alpha', 0.8)
            
            # Detect tiles for this filter
            tiles = detect_tiles(df, clustering_bandwidth)
            
            # Match observations to tiles
            df_matched = match_to_tiles(df, tiles)
            
            # Calculate depth statistics
            tile_stats = calculate_depth_statistics(
                tiles,
                df_matched,
                config['depth'],
                config['dithers'],
                config['exposure']
            )
            
            # Add filter name and parameters to tiles
            tile_stats['filter'] = filter_name
            tile_stats['dithers_per_tile'] = config['dithers']
            
            all_tiles.append(tile_stats)
            
            # Accumulate statistics
            combined_stats['n_tiles'] += len(tile_stats)
            combined_stats['complete_tiles'] += int((tile_stats['completion_pct'] >= 100).sum())
            combined_stats['tiles_with_data'] += int((tile_stats['n_exposures'] > 0).sum())
            combined_stats['total_hours'] += float(tile_stats['depth_hours'].sum())
            combined_stats['total_dithers_completed'] += int(tile_stats['dithers_completed'].sum())
        
        if not filter_data:
            raise ValueError("No valid observations found for selected filters")
        
        # Combine all tiles (use first filter's tiles for visualization)
        tiles_df = all_tiles[0] if all_tiles else pd.DataFrame()
        
        # Calculate mean depth
        if combined_stats['n_tiles'] > 0:
            combined_stats['mean_depth_hours'] = combined_stats['total_hours'] / combined_stats['n_tiles']
        
        # Generate multi-filter plot
        plot_path = OUTPUT_DIR / 'temp_multi_filter_plot.png'
        
        filter_names_str = '+'.join(filter_data.keys())
        create_multi_filter_coverage_map(
            filter_data_dict=filter_data,
            tiles_df=tiles_df,
            output_path=plot_path,
            title=f"DECam Multi-Filter Coverage: {filter_names_str}",
            plot_by_exposure=True,  # Enable exposure-based color binning
            filter_alphas=filter_alphas,  # Pass alpha values
            show_background=True  # Enable Legacy Survey background
        )
        
        # Read plot and encode as base64
        with open(plot_path, 'rb') as f:
            plot_data = base64.b64encode(f.read()).decode('utf-8')
        
        # Clean up temp plot
        plot_path.unlink()
        
        # Clean up uploaded file
        upload_path.unlink()
        
        combined_stats['plot_data'] = plot_data
        combined_stats['filters_analyzed'] = list(filter_data.keys())
        
        return JSONResponse(content={
            "status": "success",
            "message": "Analysis complete",
            "results": combined_stats
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/generate_downloads")
async def generate_downloads(
    csv_file: UploadFile = File(...),
    clustering_bandwidth: float = Form(0.5),
    filter_configs: str = Form(...)
):
    """
    Generate downloadable files (CSV stats and PNG plots)
    """
    import json
    
    try:
        # Parse filter configurations
        filter_configs_dict = json.loads(filter_configs)
        
        if not filter_configs_dict:
            raise HTTPException(status_code=400, detail="No filters selected")
        
        # Save uploaded file temporarily
        upload_path = UPLOAD_DIR / csv_file.filename
        with open(upload_path, "wb") as f:
            content = await csv_file.read()
            f.write(content)
        
        # Run full analysis with file generation for each filter
        output_files = {}
        
        for filter_name, config in filter_configs_dict.items():
            # Determine exposure filtering
            exposure_value = config['exposure'] if not config.get('plot_all', True) else 0
            
            params = {
                'target_depth_hours': config['depth'],
                'dithers_per_tile': config['dithers'],
                'exposure_per_dither': exposure_value if exposure_value > 0 else 600,  # Default for calculations
                'clustering_bandwidth': clustering_bandwidth,
                'filter_name': filter_name,
                'program_id': ''
            }
            
            # Run full analysis (generates CSV files and plots)
            result = analyze_survey(str(upload_path), params, OUTPUT_DIR)
            
            # Rename files to include filter name
            for key, filename in result.get('output_files', {}).items():
                old_path = OUTPUT_DIR / filename
                if old_path.exists():
                    # Add filter name to filename
                    new_filename = f"{filter_name}_{filename}"
                    new_path = OUTPUT_DIR / new_filename
                    old_path.rename(new_path)
                    output_files[f"{filter_name}_{key}"] = new_filename
        
        # Clean up uploaded file
        upload_path.unlink()
        
        return JSONResponse(content={
            "status": "success",
            "message": "Download files generated",
            "files": output_files
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Download generation failed: {str(e)}")


@app.get("/health")
async def health_check():
    """
    Health check endpoint for monitoring
    """
    return {"status": "healthy", "service": "DECam Analysis Tool"}


if __name__ == "__main__":
    # For local development
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )