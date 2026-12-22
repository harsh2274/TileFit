"""Generate local XYZ map tiles from ZSTD HLS vegetation-index COGs."""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from osgeo import gdal, osr
except ImportError as error:
    raise SystemExit(
        "GDAL Python bindings are required. Run this with the MSYS2 UCRT64 "
        "Python interpreter."
    ) from error


INDEX_NAMES = {
    "EVI",
    "MSAVI",
    "NBR",
    "NBR2",
    "NDMI",
    "NDVI",
    "NDWI",
    "SAVI",
    "TVI",
}
COLOR_RAMP = """\
nv 0 0 0 0
-10000 165 0 38 255
-5000 215 48 39 255
0 255 255 191 255
5000 102 189 99 255
10000 0 104 55 255
"""
LEAFLET_VERSION = "1.9.4"


def geographic_bounds(dataset):
    projection = dataset.GetProjection()
    transform = dataset.GetGeoTransform()
    if not projection or transform is None:
        raise RuntimeError("Input COG is missing its CRS or geotransform.")

    source_srs = osr.SpatialReference()
    source_srs.ImportFromWkt(projection)
    target_srs = osr.SpatialReference()
    target_srs.ImportFromEPSG(4326)
    source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_geographic = osr.CoordinateTransformation(source_srs, target_srs)

    width = dataset.RasterXSize
    height = dataset.RasterYSize
    corners = []
    for pixel, line in ((0, 0), (width, 0), (width, height), (0, height)):
        x = transform[0] + pixel * transform[1] + line * transform[2]
        y = transform[3] + pixel * transform[4] + line * transform[5]
        longitude, latitude, _ = to_geographic.TransformPoint(x, y)
        corners.append((latitude, longitude))
    return [
        [min(point[0] for point in corners), min(point[1] for point in corners)],
        [max(point[0] for point in corners), max(point[1] for point in corners)],
    ]


def write_viewer(path, layers, bounds):
    layer_json = json.dumps(layers, ensure_ascii=True)
    bounds_json = json.dumps(bounds)
    html = """\
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>HLS vegetation-index explorer</title>
  <link rel="stylesheet"
        href="https://unpkg.com/leaflet@LEAFLET_VERSION/dist/leaflet.css">
  <style>
    html, body, #map { height: 100%; margin: 0; }
    .title {
      position: absolute; z-index: 1000; top: 12px; left: 60px;
      padding: 9px 12px; border-radius: 4px; background: #fff;
      font: 600 15px/1.3 sans-serif; box-shadow: 0 1px 5px #777;
    }
    .legend {
      position: absolute; z-index: 1000; right: 12px; bottom: 24px;
      padding: 10px 12px; border-radius: 4px; background: #fff;
      font: 12px/1.5 sans-serif; box-shadow: 0 1px 5px #777;
    }
    .scale {
      width: 180px; height: 12px; margin: 4px 0;
      background: linear-gradient(90deg, #a50026, #d73027, #ffffbf,
                                  #66bd63, #006837);
    }
  </style>
</head>
<body>
  <div class="title">HLS vegetation-index explorer</div>
  <div id="map"></div>
  <div class="legend">
    Preview values use the common HLS scale factor of 0.0001.
    <div class="scale"></div>
    <span>-1.0</span><span style="float:right">+1.0</span>
  </div>
  <script src="https://unpkg.com/leaflet@LEAFLET_VERSION/dist/leaflet.js"></script>
  <script>
    const layers = LAYERS_JSON;
    const bounds = BOUNDS_JSON;
    const map = L.map("map", { maxZoom: 18 });
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: '\\u00a9 <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
    }).addTo(map);

    const overlays = {};
    for (const layer of layers) {
      overlays[layer.name] = L.tileLayer(layer.url, {
        minZoom: 3, maxNativeZoom: 12, maxZoom: 18, opacity: 0.85,
        tms: false, bounds: L.latLngBounds(bounds),
        attribution: "HLS raster preview"
      });
    }
    const initial = overlays["NDVI"] || Object.values(overlays)[0];
    if (initial) initial.addTo(map);
    L.control.layers(null, overlays, { collapsed: false }).addTo(map);
    L.control.scale().addTo(map);
    map.fitBounds(bounds);
  </script>
</body>
</html>
"""
    html = (
        html.replace("LEAFLET_VERSION", LEAFLET_VERSION)
        .replace("LAYERS_JSON", layer_json)
        .replace("BOUNDS_JSON", bounds_json)
    )
    path.write_text(html, encoding="utf-8")


def create_transparent_tile(path):
    memory_driver = gdal.GetDriverByName("MEM")
    png_driver = gdal.GetDriverByName("PNG")
    dataset = memory_driver.Create("", 256, 256, 4, gdal.GDT_Byte)
    for band_index, color_interpretation in enumerate(
        (
            gdal.GCI_RedBand,
            gdal.GCI_GreenBand,
            gdal.GCI_BlueBand,
            gdal.GCI_AlphaBand,
        ),
        start=1,
    ):
        band = dataset.GetRasterBand(band_index)
        band.Fill(0)
        band.SetColorInterpretation(color_interpretation)
    transparent_tile = png_driver.CreateCopy(str(path), dataset)
    if transparent_tile is None:
        raise RuntimeError("Could not create transparent boundary tile.")
    transparent_tile = None
    dataset = None


def fill_empty_boundary_tiles(tile_directory, bounds, transparent_tile,
                              min_zoom, max_zoom):
    south, west = bounds[0]
    north, east = bounds[1]
    max_latitude = 85.05112878

    def tile_x(longitude, zoom):
        return int(math.floor((longitude + 180.0) / 360.0 * (1 << zoom)))

    def tile_y(latitude, zoom):
        latitude = max(-max_latitude, min(max_latitude, latitude))
        latitude_radians = math.radians(latitude)
        mercator_y = math.asinh(math.tan(latitude_radians))
        return int(
            math.floor(
                (1.0 - mercator_y / math.pi) / 2.0 * (1 << zoom)
            )
        )

    created = 0
    for zoom in range(min_zoom, max_zoom + 1):
        scale = 1 << zoom
        first_x = max(0, tile_x(west, zoom))
        last_x = min(scale - 1, tile_x(east, zoom))
        first_y = max(0, tile_y(north, zoom))
        last_y = min(scale - 1, tile_y(south, zoom))
        for x in range(first_x, last_x + 1):
            for y in range(first_y, last_y + 1):
                tile_path = tile_directory / str(zoom) / str(x) / f"{y}.png"
                if not tile_path.exists():
                    tile_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(transparent_tile, tile_path)
                    created += 1
    return created


def create_viewer(cog_directory, output_directory, min_zoom, max_zoom):
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing viewer directory: {output_directory}"
        )

    tile_generator = shutil.which("gdal2tiles.py")
    if tile_generator is None:
        bundled_script = Path(sys.prefix) / "bin" / "gdal2tiles.py"
        if bundled_script.is_file():
            tile_generator = str(bundled_script)
    if tile_generator is None:
        raise FileNotFoundError(
            "gdal2tiles.py was not found; add the MSYS2 UCRT64 bin directory "
            "to PATH."
        )

    inputs = []
    for path in sorted(cog_directory.glob("*_zstd_cog.tif")):
        match = re.search(r"\.([A-Z0-9]+)_zstd_cog\.tif$", path.name)
        if match and match.group(1) in INDEX_NAMES:
            inputs.append((match.group(1), path))
    if not inputs:
        raise FileNotFoundError(
            f"No ZSTD vegetation-index COGs found in {cog_directory}"
        )

    gdal.UseExceptions()
    output_directory.mkdir(parents=True)
    layers = []
    with tempfile.TemporaryDirectory(prefix="hls_map_") as temporary:
        temporary_directory = Path(temporary)
        color_file = temporary_directory / "vegetation_index.txt"
        color_file.write_text(COLOR_RAMP, encoding="ascii")
        transparent_tile = temporary_directory / "transparent.png"
        create_transparent_tile(transparent_tile)

        for index, source_path in inputs:
            dataset = gdal.Open(str(source_path), gdal.GA_ReadOnly)
            if dataset is None:
                raise RuntimeError(f"Could not open input COG: {source_path}")
            bounds = geographic_bounds(dataset)
            preview_path = temporary_directory / f"{index}.tif"
            tile_directory = output_directory / "tiles" / index
            tile_directory.parent.mkdir(parents=True, exist_ok=True)

            options = gdal.DEMProcessingOptions(
                colorFilename=str(color_file),
                addAlpha=True,
                creationOptions=["COMPRESS=DEFLATE", "TILED=YES"],
            )
            preview = gdal.DEMProcessing(
                str(preview_path),
                dataset,
                "color-relief",
                options=options,
            )
            if preview is None:
                raise RuntimeError(f"Could not colorize {source_path}")
            preview = None
            dataset = None

            command = [
                sys.executable,
                tile_generator,
                "--xyz",
                "--webviewer=none",
                "--quiet",
                "--processes=2",
                f"--zoom={min_zoom}-{max_zoom}",
                str(preview_path),
                str(tile_directory),
            ]
            subprocess.run(command, check=True, env=os.environ.copy())
            empty_tile_count = fill_empty_boundary_tiles(
                tile_directory,
                bounds,
                transparent_tile,
                min_zoom,
                max_zoom,
            )
            tile_count = sum(1 for _ in tile_directory.rglob("*.png"))
            if tile_count == 0:
                raise RuntimeError(f"No map tiles were generated for {index}")
            layers.append(
                {
                    "name": index,
                    "url": f"tiles/{index}/{{z}}/{{x}}/{{y}}.png",
                }
            )
            print(
                f"Generated {tile_count} {index} map tiles "
                f"({empty_tile_count} transparent boundary tiles)"
            )

    write_viewer(output_directory / "index.html", layers, bounds)
    print(f"Open {output_directory / 'index.html'} via a local HTTP server.")


def main():
    parser = argparse.ArgumentParser(
        description="Build a local Leaflet viewer for ZSTD HLS index COGs."
    )
    parser.add_argument("cog_directory", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="Viewer output directory (default: <cog_directory>/map_viewer)",
    )
    parser.add_argument("--min-zoom", type=int, default=3)
    parser.add_argument("--max-zoom", type=int, default=12)
    arguments = parser.parse_args()

    if arguments.min_zoom < 0 or arguments.max_zoom < arguments.min_zoom:
        parser.error("zoom levels must satisfy 0 <= min-zoom <= max-zoom")

    cog_directory = arguments.cog_directory.resolve()
    output_directory = arguments.output or cog_directory / "map_viewer"
    output_directory = output_directory.resolve()
    try:
        create_viewer(
            cog_directory,
            output_directory,
            arguments.min_zoom,
            arguments.max_zoom,
        )
    except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
