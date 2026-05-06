import cdsapi

def download_era5(year):
    c = cdsapi.Client()

    c.retrieve(
        "reanalysis-era5-land",
        {
            "variable": [
                "2m_temperature",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "total_precipitation"
            ],

            "year": year,

            "month": [
                "01","02","03","04","05","06",
                "07","08","09","10","11","12"
            ],

            "day": [
                "01","02","03","04","05","06","07",
                "08","09","10","11","12","13","14",
                "15","16","17","18","19","20","21",
                "22","23","24","25","26","27","28"
            ],

            "time": "00:00",

            # India bounding box
            # [North, West, South, East]
            "area": [35.0, 68.0, 7.5, 97.0],

            "format": "netcdf"
        },

        f"data/raw/era5/era5_{year}.nc"
    )

    print(f"✅ ERA5 data downloaded for {year}")
