"""
compute_cw.py
=============
Hitung solusi Clarke-Wright Savings (baseline deterministik) dan
simpan hasilnya ke results/cw_result_bandung.json.

Jalankan setelah fetch_road_matrix.py (pakai road matrix OSRM jika tersedia).
"""
import os, sys, json, time
import numpy as np

_BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _BASE)
from cvrp_core import (parse_instance, clarke_wright_savings, clarke_wright_directed,
                       is_feasible, route_distance, route_stats)

DATA_DIR  = os.path.join(_BASE, "dataset")
ROAD_JSON = os.path.join(DATA_DIR, "road_matrix_bandung.json")
OUT_JSON  = os.path.join(_BASE, "results", "cw_result_bandung.json")
os.makedirs(os.path.join(_BASE, "results"), exist_ok=True)

SPEED_KMH   = 40.0
SERVICE_MIN = 5.0

def est_route_times(routes, instance, alpha=1.0):
    """
    Hitung waktu tiap rute: t_r = (d_r/v0) * alpha + s * n_r
    Return list waktu (menit) per rute.
    """
    depot = instance.depot_id
    times = []
    for r in routes:
        if not r:
            continue
        d = route_distance(r, instance)
        drive = (d / 1000.0 / SPEED_KMH * 60.0) * alpha
        svc   = len(r) * SERVICE_MIN
        times.append(round(drive + svc, 2))
    return times

# ── Audit simetri matriks OSRM ────────────────────────────────────────────────
if os.path.exists(ROAD_JSON):
    with open(ROAD_JSON) as f:
        _rm_audit = json.load(f)
    _dm_audit = np.array(_rm_audit["distance_m"], dtype=float)
    _n = _dm_audit.shape[0]
    asym_pairs, max_diff, total = 0, 0.0, 0
    for i in range(_n):
        for j in range(i+1, _n):
            d = abs(_dm_audit[i,j] - _dm_audit[j,i])
            total += 1
            if d > 0:
                asym_pairs += 1
                max_diff = max(max_diff, d)
    print(f"\nAudit simetri OSRM: {asym_pairs}/{total} pasang asimetris ({asym_pairs/total*100:.1f}%), max diff={max_diff:.0f}m")
    print("  CATATAN: CW savings formula mengasumsikan simetri — hasil CW perlu interpretasi hati-hati")
    print("  Matriks dipakai langsung oleh semua solver (metaheuristik + CW route cost), hanya savings yang diasumsikan simetris")

xml_files = [f.replace(".xml","") for f in os.listdir(DATA_DIR) if f.endswith(".xml")]

results = {}
for inst_name in xml_files:
    xp = os.path.join(DATA_DIR, f"{inst_name}.xml")
    instance = parse_instance(xp)

    # Patch dengan road matrix OSRM
    if os.path.exists(ROAD_JSON):
        with open(ROAD_JSON) as f:
            rm = json.load(f)
        dm = np.array(rm["distance_m"], dtype=float)
        if dm.shape == instance.dist_matrix.shape:
            instance.dist_matrix = dm
            circuity = rm.get("circuity_factor", 1.0)
        else:
            circuity = 1.0
    else:
        circuity = 1.0

    # Jalankan keduanya: symmetric CW dan directed (asymmetric) CW
    t0 = time.perf_counter()
    dist_sym, routes_sym = clarke_wright_savings(instance)
    t_sym = time.perf_counter() - t0

    t0 = time.perf_counter()
    dist_dir, routes_dir = clarke_wright_directed(instance)
    t_dir = time.perf_counter() - t0

    # Pilih yang lebih baik (lebih pendek) sebagai hasil utama
    if dist_dir < dist_sym and is_feasible(routes_dir, instance):
        dist_val, routes, cw_variant = dist_dir, routes_dir, "directed"
    else:
        dist_val, routes, cw_variant = dist_sym, routes_sym, "symmetric"
    t1 = t_sym + t_dir  # total waktu

    print(f"  CW symmetric : {dist_sym:,.0f} m, {len(routes_sym)} routes, feasible={is_feasible(routes_sym,instance)}")
    print(f"  CW directed  : {dist_dir:,.0f} m, {len(routes_dir)} routes, feasible={is_feasible(routes_dir,instance)}")
    print(f"  Dipilih      : {cw_variant} ({dist_val:,.0f} m)")

    feasible  = is_feasible(routes, instance)
    n_routes  = len([r for r in routes if r])
    r_max, r_mean, r_std = route_stats(routes, instance)

    utils = [sum(instance.demands[c] for c in r) / instance.capacity * 100
             for r in routes if r]

    # Waktu per kondisi kemacetan
    t_off_peak  = est_route_times(routes, instance, alpha=1.0)
    t_morning   = est_route_times(routes, instance, alpha=1.6)
    t_afternoon = est_route_times(routes, instance, alpha=1.5)

    co2_kg = round(dist_val / 1000.0 * 0.35 * 2.68, 2)

    res = {
        "instance":         inst_name,
        "algorithm":        "CW",
        "distance_m":       round(dist_val, 2),
        "n_routes":         n_routes,
        "feasible":         feasible,
        "n_vehicles_max":   instance.n_vehicles,
        "capacity":         instance.capacity,
        "circuity":         circuity,
        "util_avg":         round(float(np.mean(utils)), 4) if utils else None,
        "util_min":         round(min(utils), 4) if utils else None,
        "util_max":         round(max(utils), 4) if utils else None,
        "route_max_dist_m": round(r_max, 2),
        "route_mean_dist_m":round(r_mean, 2),
        "route_std_dist_m": round(r_std, 2),
        "co2_kg":           co2_kg,
        "cw_variant":       cw_variant,
        "dist_symmetric_m": round(dist_sym, 2),
        "dist_directed_m":  round(dist_dir, 2),
        "n_routes_sym":     len([r for r in routes_sym if r]),
        "n_routes_dir":     len([r for r in routes_dir if r]),
        "time_sec":         round(t1, 4),
        # Per-rute waktu (menit)
        "route_times_off_peak":  t_off_peak,
        "route_times_morning":   t_morning,
        "route_times_afternoon": t_afternoon,
        # Ringkasan waktu (max, mean)
        "time_max_off_peak_min":  round(max(t_off_peak), 1)  if t_off_peak  else None,
        "time_max_morning_min":   round(max(t_morning), 1)   if t_morning   else None,
        "time_max_afternoon_min": round(max(t_afternoon), 1) if t_afternoon else None,
        "time_mean_off_peak_min": round(float(np.mean(t_off_peak)), 1)  if t_off_peak  else None,
        "time_mean_morning_min":  round(float(np.mean(t_morning)), 1)   if t_morning   else None,
        "time_mean_afternoon_min":round(float(np.mean(t_afternoon)), 1) if t_afternoon else None,
    }
    results[inst_name] = res

    print(f"\n[{inst_name}] Clarke-Wright Savings")
    print(f"  Distance : {dist_val:,.0f} m  ({dist_val/1000:.2f} km)")
    print(f"  Routes   : {n_routes} / {instance.n_vehicles}")
    print(f"  Feasible : {feasible}")
    print(f"  CO2      : {co2_kg} kg/hari")
    print(f"  Util     : avg={res['util_avg']:.1f}%  min={res['util_min']:.1f}%  max={res['util_max']:.1f}%")
    print(f"  Route dist: max={r_max:.0f}m  mean={r_mean:.0f}m  std={r_std:.0f}m")
    print(f"  Waktu max (off-peak): {res['time_max_off_peak_min']} menit")
    print(f"  Waktu max (pagi 1.6x): {res['time_max_morning_min']} menit")
    print(f"  Waktu max (siang 1.5x): {res['time_max_afternoon_min']} menit")
    print(f"  Comp time: {t1:.4f} s")

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nOutput: {OUT_JSON}")
