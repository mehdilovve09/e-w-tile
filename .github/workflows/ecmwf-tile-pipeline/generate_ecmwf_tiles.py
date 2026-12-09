#!/usr/bin/env python3
"""
تبدیل داده‌های خام مدل اروپایی ECMWF OpenData (IFS 0.25°)
به تایل‌های استاندارد Web Mercator (z/x/y PNG 256x256)
و آپلود مستقیم به Cloudflare R2 (با تایم‌زون رسمی ایران Asia/Tehran).
"""

import json
import math
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import boto3
import cfgrib
import numpy as np
import xarray as xr
from ecmwf.opendata import Client
from PIL import Image, ImageDraw

LAT_MIN, LAT_MAX = 15.0, 48.0
LON_MIN, LON_MAX = 30.0, 72.0

ZOOM_LEVELS = [3, 4, 5, 6]
# ۳ روز اول هر ۳ ساعت (۰..۷۲) + ۴ روز بعدی هر ۶ ساعت (۷۸..۱۶۸) = ۷ روز (۴۱ فریم)
STEPS_HOURS = list(range(0, 75, 3)) + list(range(78, 174, 6))

TEHRAN_TZ = timezone(timedelta(hours=3, minutes=30))


def deg2tile(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def sample_grid_mercator(
    field: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    z: int,
    x: int,
    y: int,
    size: int = 256,
) -> np.ndarray:
    n = 2.0 ** z
    px = np.arange(size, dtype=np.float64) + 0.5
    py = np.arange(size, dtype=np.float64) + 0.5

    lon_grid = (x + px / size) / n * 360.0 - 180.0
    y_norm = y + py / size
    lat_grid = np.degrees(np.arctan(np.sinh(math.pi * (1.0 - 2.0 * y_norm / n))))

    if lats[0] > lats[-1]:
        lats = lats[::-1]
        field = field[::-1, :]

    lat_min, lat_max = lats[0], lats[-1]
    lon_min, lon_max = lons[0], lons[-1]
    d_lat = (lat_max - lat_min) / (len(lats) - 1)
    d_lon = (lon_max - lon_min) / (len(lons) - 1)

    fy = (lat_grid - lat_min) / d_lat
    fx = (lon_grid - lon_min) / d_lon

    valid_y = (fy >= 0) & (fy <= len(lats) - 1)
    valid_x = (fx >= 0) & (fx <= len(lons) - 1)

    fy_c = np.clip(fy, 0, len(lats) - 1.0001)
    fx_c = np.clip(fx, 0, len(lons) - 1.0001)

    y0 = np.floor(fy_c).astype(np.int32)
    x0 = np.floor(fx_c).astype(np.int32)
    dy = (fy_c - y0)[:, None]
    dx = (fx_c - x0)[None, :]

    v00 = field[y0[:, None], x0[None, :]]
    v01 = field[y0[:, None], x0[None, :] + 1]
    v10 = field[y0[:, None] + 1, x0[None, :]]
    v11 = field[y0[:, None] + 1, x0[None, :] + 1]

    out = (v00 * (1 - dx) + v01 * dx) * (1 - dy) + (v10 * (1 - dx) + v11 * dx) * dy
    mask = valid_y[:, None] & valid_x[None, :]
    return np.where(mask, out, np.nan)


def colorize_lut(val: np.ndarray, stops: list[tuple[float, tuple[int, int, int, int]]]) -> np.ndarray:
    h, w = val.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = ~np.isnan(val)
    if not np.any(valid):
        return rgba

    xs = np.array([s[0] for s in stops], dtype=np.float64)
    cs = np.array([s[1] for s in stops], dtype=np.float64)
    v = val[valid]

    for ch in range(4):
        rgba[..., ch][valid] = np.clip(np.interp(v, xs, cs[:, ch]), 0, 255).astype(np.uint8)
    return rgba


PRECIP_STOPS = [
    (0.08, (66, 165, 245, 0)),
    (0.15, (66, 165, 245, 130)),
    (0.50, (0, 188, 212, 175)),
    (2.00, (76, 175, 80, 195)),
    (5.00, (255, 193, 7, 210)),
    (10.0, (255, 87, 34, 225)),
    (20.0, (156, 39, 176, 235)),
]

CLOUD_STOPS = [
    (10.0, (255, 255, 255, 0)),
    (30.0, (241, 245, 249, 95)),
    (60.0, (226, 232, 240, 155)),
    (95.0, (203, 213, 225, 205)),
]

TEMP_STOPS = [
    (-15.0, (21, 101, 192, 165)),
    (0.0, (3, 169, 244, 155)),
    (10.0, (0, 188, 212, 150)),
    (20.0, (139, 195, 74, 150)),
    (30.0, (255, 193, 7, 165)),
    (38.0, (255, 87, 34, 175)),
    (46.0, (183, 28, 28, 185)),
]

WIND_STOPS = [
    (4.0, (125, 211, 252, 0)),
    (15.0, (56, 189, 248, 85)),
    (35.0, (74, 222, 128, 115)),
    (60.0, (250, 204, 21, 145)),
    (85.0, (249, 115, 22, 175)),
]

SNOW_STOPS = [
    (1.0, (186, 230, 253, 0)),
    (3.0, (125, 211, 252, 140)),
    (15.0, (56, 189, 248, 175)),
    (40.0, (139, 92, 246, 200)),
    (80.0, (217, 70, 239, 225)),
    (150.0, (244, 63, 94, 235)),
]


def save_tile_if_non_empty(img: Image.Image, out_dir: str, filename: str) -> bool:
    """ذخیره تایل فقط در صورت داشتن حداقل یک پیکسل غیرشفاف (بدون افت دقت)."""
    if img.getchannel("A").getbbox() is None:
        return False
    os.makedirs(out_dir, exist_ok=True)
    img.save(os.path.join(out_dir, filename))
    return True


def render_wind_tile(
    u: np.ndarray, v: np.ndarray, lats: np.ndarray, lons: np.ndarray, z: int, x: int, y: int
) -> Image.Image:
    u_px = sample_grid_mercator(u, lats, lons, z, x, y)
    v_px = sample_grid_mercator(v, lats, lons, z, x, y)
    speed_kmh = np.hypot(u_px, v_px) * 3.6
    rgba = colorize_lut(speed_kmh, WIND_STOPS)
    img = Image.fromarray(rgba, mode="RGBA")
    draw = ImageDraw.Draw(img)

    step = 64
    for py in range(32, 256, step):
        for px in range(32, 256, step):
            spd = speed_kmh[py, px]
            uu = u_px[py, px]
            vv = v_px[py, px]
            if np.isnan(spd) or spd < 4.0:
                continue
            mag = math.hypot(uu, vv)
            if mag < 1e-3:
                continue
            dx = uu / mag
            dy = -vv / mag
            x0, y0 = px - dx * 9, py - dy * 9
            x1, y1 = px + dx * 9, py + dy * 9
            draw.line((x0, y0, x1, y1), fill=(30, 41, 59, 215), width=2)
            ang = math.atan2(dy, dx)
            for sign in (-1, 1):
                hx = x1 - 5.5 * math.cos(ang + sign * 0.55)
                hy = y1 - 5.5 * math.sin(ang + sign * 0.55)
                draw.line((x1, y1, hx, hy), fill=(30, 41, 59, 215), width=2)
    return img


def render_pressure_tile(
    msl_hpa: np.ndarray, lats: np.ndarray, lons: np.ndarray, z: int, x: int, y: int
) -> Image.Image:
    p_px = sample_grid_mercator(msl_hpa, lats, lons, z, x, y)
    if np.all(np.isnan(p_px)):
        return Image.new("RGBA", (256, 256), (0, 0, 0, 0))

    step = 4.0 if z <= 4 else 2.0
    gy, gx = np.gradient(p_px)
    grad = np.maximum(np.hypot(gx, gy), 1e-4)

    mod = np.mod(p_px, step)
    dist_hpa = np.minimum(mod, step - mod)
    dist_px = dist_hpa / grad

    alpha = np.clip((1.35 - dist_px) * 210.0, 0.0, 220.0)
    alpha = np.where(np.isnan(p_px), 0.0, alpha).astype(np.uint8)

    rgba = np.zeros((256, 256, 4), dtype=np.uint8)
    rgba[..., 0] = 30
    rgba[..., 1] = 41
    rgba[..., 2] = 59
    rgba[..., 3] = alpha
    return Image.fromarray(rgba, mode="RGBA")


def upload_directory_to_r2(local_dir: str, prefix: str) -> None:
    account_id = os.environ["R2_ACCOUNT_ID"]
    access_key = os.environ["R2_ACCESS_KEY_ID"]
    secret_key = os.environ["R2_SECRET_ACCESS_KEY"]
    bucket = os.environ["R2_BUCKET_NAME"]

    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
    )

    files_to_upload = []
    for root, _, files in os.walk(local_dir):
        for fname in files:
            full_path = os.path.join(root, fname)
            rel = os.path.relpath(full_path, local_dir).replace("\\", "/")
            key = f"{prefix}/{rel}" if prefix else rel
            files_to_upload.append((full_path, key))

    def _upload(item: tuple[str, str]):
        full_path, key = item
        ctype = "application/json" if key.endswith(".json") else "image/png"
        cache_ctrl = "public, max-age=300" if key.endswith(".json") else "public, max-age=21600"
        s3.upload_file(
            full_path,
            bucket,
            key,
            ExtraArgs={"ContentType": ctype, "CacheControl": cache_ctrl},
        )

    with ThreadPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(_upload, item) for item in files_to_upload]
        for fut in as_completed(futures):
            fut.result()
    print(f"Uploaded {len(files_to_upload)} files to R2 bucket '{bucket}'.")


def main():
    work_dir = tempfile.mkdtemp(prefix="ecmwf_")
    grib_path = os.path.join(work_dir, "ifs_latest.grib2")
    out_dir = os.path.join(work_dir, "tiles")
    os.makedirs(out_dir, exist_ok=True)

    print("Downloading ECMWF OpenData IFS 0.25° ...")
    client = Client(source="ecmwf", model="ifs", resol="0p25")
    result = client.retrieve(
        step=STEPS_HOURS,
        type="fc",
        param=["tp", "tcc", "2t", "msl", "10u", "10v", "sd"],
        target=grib_path,
    )
    run_dt_utc = result.datetime.replace(tzinfo=timezone.utc)
    run_id = run_dt_utc.strftime("%Y%m%d_%H%M")
    print(f"Downloaded ECMWF run: {run_id}")

    def crop(ds):
        lat_slice = slice(LAT_MAX + 2, LAT_MIN - 2) if ds.latitude[0] > ds.latitude[-1] else slice(LAT_MIN - 2, LAT_MAX + 2)
        return ds.sel(latitude=lat_slice, longitude=slice(LON_MIN - 2, LON_MAX + 2))

    # جستجوی خودکار همه متغیرها در تمام سطوح GRIB2
    all_ds = cfgrib.open_datasets(grib_path, backend_kwargs={"indexpath": ""})
    vars_map = {}
    for ds in all_ds:
        cropped = crop(ds)
        for vname in cropped.data_vars:
            if vname not in vars_map:
                vars_map[vname] = cropped

    print(f"Available GRIB variables: {list(vars_map.keys())}")

    ds_tp = vars_map["tp"]
    lats = ds_tp.latitude.values.astype(np.float64)
    lons = ds_tp.longitude.values.astype(np.float64)

    tp_all = ds_tp["tp"].values * 1000.0
    precip_rate = np.zeros_like(tp_all)
    for i in range(1, len(STEPS_HOURS)):
        dt_h = STEPS_HOURS[i] - STEPS_HOURS[i - 1]
        precip_rate[i] = np.maximum(0.0, (tp_all[i] - tp_all[i - 1]) / dt_h)
    if len(STEPS_HOURS) > 1:
        precip_rate[0] = precip_rate[1]

    tcc_raw = vars_map["tcc"]["tcc"].values
    tcc_pct = np.clip(tcc_raw * 100.0 if np.nanmax(tcc_raw) <= 1.5 else tcc_raw, 0.0, 100.0)
    temp_c = vars_map["t2m"]["t2m"].values - 273.15
    msl_hpa = vars_map["msl"]["msl"].values / 100.0
    u10 = vars_map["u10"]["u10"].values
    v10 = vars_map["v10"]["v10"].values

    # عمق برف (sd در ECMWF معادل آب برف بر حسب متر است؛ ضربدر 1000 تقریباً معادل سانتی‌متر برف)
    if "sde" in vars_map:
        snow_cm = vars_map["sde"]["sde"].values * 100.0
    elif "sd" in vars_map:
        snow_cm = vars_map["sd"]["sd"].values * 1000.0
    else:
        snow_cm = None

    frames_meta = []
    saved_tiles = 0
    skipped_tiles = 0

    for i, step_h in enumerate(STEPS_HOURS):
        valid_utc = run_dt_utc + timedelta(hours=step_h)
        valid_epoch = int(valid_utc.timestamp())
        valid_tehran = valid_utc.astimezone(TEHRAN_TZ)
        step_dir = f"s{step_h:03d}"

        frames_meta.append({
            "step": step_h,
            "time_epoch": valid_epoch,
            "tehran_iso": valid_tehran.isoformat(),
            "path": f"runs/{run_id}/{step_dir}",
        })

        for z in ZOOM_LEVELS:
            x_min, y_max = deg2tile(LAT_MIN, LON_MIN, z)
            x_max, y_min = deg2tile(LAT_MAX, LON_MAX, z)
            for x in range(x_min, x_max + 1):
                for y in range(y_min, y_max + 1):
                    fname = f"{y}.png"

                    p_px = sample_grid_mercator(precip_rate[i], lats, lons, z, x, y)
                    p_img = Image.fromarray(colorize_lut(p_px, PRECIP_STOPS), mode="RGBA")
                    p_out = os.path.join(out_dir, "runs", run_id, step_dir, "precip", str(z), str(x))
                    if save_tile_if_non_empty(p_img, p_out, fname):
                        saved_tiles += 1
                    else:
                        skipped_tiles += 1

                    c_px = sample_grid_mercator(tcc_pct[i], lats, lons, z, x, y)
                    c_img = Image.fromarray(colorize_lut(c_px, CLOUD_STOPS), mode="RGBA")
                    c_out = os.path.join(out_dir, "runs", run_id, step_dir, "clouds", str(z), str(x))
                    if save_tile_if_non_empty(c_img, c_out, fname):
                        saved_tiles += 1
                    else:
                        skipped_tiles += 1

                    t_px = sample_grid_mercator(temp_c[i], lats, lons, z, x, y)
                    t_img = Image.fromarray(colorize_lut(t_px, TEMP_STOPS), mode="RGBA")
                    t_out = os.path.join(out_dir, "runs", run_id, step_dir, "temp", str(z), str(x))
                    if save_tile_if_non_empty(t_img, t_out, fname):
                        saved_tiles += 1
                    else:
                        skipped_tiles += 1

                    w_img = render_wind_tile(u10[i], v10[i], lats, lons, z, x, y)
                    w_out = os.path.join(out_dir, "runs", run_id, step_dir, "wind", str(z), str(x))
                    if save_tile_if_non_empty(w_img, w_out, fname):
                        saved_tiles += 1
                    else:
                        skipped_tiles += 1

                    pr_img = render_pressure_tile(msl_hpa[i], lats, lons, z, x, y)
                    pr_out = os.path.join(out_dir, "runs", run_id, step_dir, "pressure", str(z), str(x))
                    if save_tile_if_non_empty(pr_img, pr_out, fname):
                        saved_tiles += 1
                    else:
                        skipped_tiles += 1

                    if snow_cm is not None:
                        sn_px = sample_grid_mercator(snow_cm[i], lats, lons, z, x, y)
                        sn_img = Image.fromarray(colorize_lut(sn_px, SNOW_STOPS), mode="RGBA")
                        sn_out = os.path.join(out_dir, "runs", run_id, step_dir, "snow", str(z), str(x))
                        if save_tile_if_non_empty(sn_img, sn_out, fname):
                            saved_tiles += 1
                        else:
                            skipped_tiles += 1

        print(f"Rendered step +{step_h:03d}h ({valid_tehran.strftime('%Y-%m-%d %H:%M IRST')})")

    print(f"Tile summary: saved={saved_tiles}, skipped_empty={skipped_tiles}")

    manifest = {
        "model": "ECMWF-IFS-0.25",
        "run_id": run_id,
        "generated_utc": run_dt_utc.isoformat(),
        "generated_tehran": run_dt_utc.astimezone(TEHRAN_TZ).isoformat(),
        "min_zoom": min(ZOOM_LEVELS),
        "max_zoom": max(ZOOM_LEVELS),
        "frames": frames_meta,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if os.environ.get("R2_ACCOUNT_ID"):
        upload_directory_to_r2(out_dir, prefix="")
    else:
        print(f"Dry run complete. Tiles saved at: {out_dir}")

    if os.environ.get("R2_ACCOUNT_ID"):
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
