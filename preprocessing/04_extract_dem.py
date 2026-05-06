import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dem_utils import extract_all_dem_zips

extract_all_dem_zips(
    zip_dir="data/raw/dem/zip",
    out_dir="data/raw/dem/hgt"
)
