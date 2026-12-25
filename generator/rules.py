"""Rule-based labeler for RF-Distill snapshots.

The labeler is the ground truth: every generated snapshot is re-labeled with
`label()` and kept only when the result matches the class it was generated for.
Teacher answers are later filtered against the same labels.

Thresholds come from RF_DOMAIN_KNOWLEDGE.md (sections 2-4). They are generic
engineering rules, not operator data.
"""

# ---------------------------------------------------------------- thresholds
RSRP_WEAK_DBM = -100.0        # mean RSRP below this = weak coverage
BAD_RSRP_PCT_WEAK = 20.0      # share of MR < -105 dBm at or above this = weak coverage
RSRP_GOOD_DBM = -95.0         # RSRP at or above this = coverage is not the problem
SINR_LOW_DB = 3.0             # mean SINR below this = quality problem
TA_OVERSHOOT_X_ISD = 2.5      # TA p90 above this multiple of ISD = overshooting
PRB_CONGESTED_PCT = 90.0      # busy-hour PRB at or above this ...
THR_BAD_MBPS = 3.0            # ... together with user throughput below this = congestion
PRB_HIGH_PCT = 80.0           # busy-hour PRB at or above this = high load
AVAIL_LOW_PCT = 80.0          # availability below this = cell down
PLAN_GAP_DB = 10.0            # |actual - planned RSRP| at or above this = config mismatch
NR_BAD_COV_SHARE = 0.40       # 5G MR share < -105 dBm at or above this ...
NR_CONV_LOW = 0.40            # ... with 5G conversion k below this = weak 5G footprint
NR_CONV_MAX = 1.0             # k above this is physically impossible = mapping error
LOWDEM_USER_RATIO = 0.50      # users at or below this share of peer median ...
LOWDEM_THR_RATIO = 0.85       # ... while thr >= 85% of peer,
LOWDEM_PRB_DELTA = 10.0       # PRB <= peer + 10 pt,
LOWDEM_RSRP_DELTA = 2.0       # RSRP >= peer - 2 dB  = demand/marketing problem
MIN_HOURS = 20                # fewer observed hours than this = insufficient data

CLASSES = [
    "normal",
    "coverage_weak",
    "interference_quality",
    "overshooting",
    "congestion",
    "high_load_ok",
    "low_demand",
    "dead_or_sleeping_cell",
    "weak_5g_footprint",
    "sector_mapping_error",
    "config_mismatch",
    "insufficient_data",
]

RECOMMENDATIONS = {
    "normal": [
        "Tidak perlu tindakan; lanjutkan monitoring rutin.",
    ],
    "coverage_weak": [
        "Cek tilt/azimuth dan tinggi antena terhadap area yang dilayani.",
        "Naikkan daya atau tambah layer low band (L700/L900) bila tersedia.",
        "Bila jarak ke site tetangga jauh, ajukan site baru atau small cell.",
    ],
    "interference_quality": [
        "Cari cell tetangga yang overshooting ke area ini dan lakukan downtilt/kurangi daya.",
        "Cek interferensi UL eksternal dan konflik PCI/neighbor.",
        "Optimasi parameter handover agar UE tidak tertahan di sel yang lemah.",
    ],
    "overshooting": [
        "Downtilt (mekanik/elektrik) atau kurangi daya agar footprint kembali ke ISD.",
        "Pertimbangkan antena beam sempit atau digital tilt/azimuth.",
        "Verifikasi tinggi antena dan objek pemantul di jalur sinyal.",
    ],
    "congestion": [
        "Tambah kapasitas: carrier high band baru atau upgrade TxRx (8T8R/32T32R).",
        "Load balancing ke layer/sel tetangga yang masih longgar.",
        "Prioritaskan 5G on-air di sektor ini untuk offload trafik.",
    ],
    "high_load_ok": [
        "Throughput masih layak; pantau tren PRB mingguan.",
        "Siapkan rencana kapasitas bila PRB terus naik mendekati 90%.",
    ],
    "low_demand": [
        "KPI network setara dengan peer; bukan masalah radio.",
        "Eskalasi ke tim marketing/sales untuk akuisisi dan aktivasi pelanggan.",
    ],
    "dead_or_sleeping_cell": [
        "Cek alarm hardware, transmisi, dan status cell di OSS.",
        "Lakukan reset/unlock cell bila sleeping, lalu verifikasi trafik kembali.",
    ],
    "weak_5g_footprint": [
        "Optimasi coverage 5G: SSB power boost dan penyesuaian tilt NR.",
        "Cek parameter penambahan 5G (B1 threshold, anchor band NSA).",
        "Verifikasi area layanan NR vs anchor 4G; pertimbangkan site 5G tambahan.",
    ],
    "sector_mapping_error": [
        "Konversi 5G > 1 tidak mungkin secara fisik; perbaiki mapping sektor 4G-5G di inventory.",
        "Jangan pakai sektor ini untuk analisis adopsi 5G sebelum mapping benar.",
    ],
    "config_mismatch": [
        "Verifikasi tilt, azimuth, tinggi, dan daya di lapangan terhadap database.",
        "Perbarui database konfigurasi lalu ulangi prediksi coverage.",
    ],
    "insufficient_data": [
        "Jam terobservasi kurang; ambil ulang data atau isi dari hari dan jam yang sama minggu lain.",
        "Jangan menyimpulkan root cause sebelum data lengkap.",
    ],
}


def conversion_k(s):
    nr = s.get("nr")
    if not nr or not nr.get("ue_5g_capable_on_4g"):
        return None
    return nr["rrc_user"] / nr["ue_5g_capable_on_4g"]


def detect_quality_issues(s):
    """Find data-quality issues visible in the snapshot itself.

    Returns (cleaned_copy, flags). Unusable values become None; a PRB written
    as a 0-1 ratio is rescaled to percent.
    """
    import copy
    c = copy.deepcopy(s)
    k = c["kpi"]
    flags = []
    if k["cqi_avg"] < 0:
        flags.append("sentinel_value:cqi_avg"); k["cqi_avg"] = None
    elif k["cqi_avg"] > 15:
        flags.append("ratio_summed:cqi_avg"); k["cqi_avg"] = None
    if k["drop_rate_pct"] < 0:
        flags.append("sentinel_value:drop_rate_pct"); k["drop_rate_pct"] = None
    if k["cssr_pct"] > 100:
        flags.append("ratio_summed:cssr_pct"); k["cssr_pct"] = None
    if k["rsrp_avg_dbm"] > -44:
        flags.append("placeholder_zero:rsrp_avg_dbm"); k["rsrp_avg_dbm"] = None
    if 0 < k["prb_dl_util_pct"] <= 1.0 and k["rrc_user"] >= 5:
        flags.append("unit_mismatch:prb_dl_util_pct")
        k["prb_dl_util_pct"] = round(k["prb_dl_util_pct"] * 100, 1)
    return c, flags


def label(s):
    """Return the root-cause class of a snapshot (clean, or cleaned by
    detect_quality_issues: a None RSRP skips the rules that need it)."""
    k, ctx, peer = s["kpi"], s["context"], s["peer_median"]
    rsrp = k["rsrp_avg_dbm"]

    if s["hours_observed"] < MIN_HOURS:
        return "insufficient_data"
    if (k["availability_pct"] < AVAIL_LOW_PCT
            or (k["prb_dl_util_pct"] >= 99 and k["payload_gb_day"] < 0.01)
            or (k["rrc_user"] < 1 and k["payload_gb_day"] < 0.01)):
        return "dead_or_sleeping_cell"

    kk = conversion_k(s)
    if kk is not None and kk > NR_CONV_MAX:
        return "sector_mapping_error"
    if rsrp is not None and abs(rsrp - ctx["planned_rsrp_dbm"]) >= PLAN_GAP_DB:
        return "config_mismatch"
    if k["prb_dl_util_pct"] >= PRB_CONGESTED_PCT and k["dl_thr_user_mbps"] < THR_BAD_MBPS:
        return "congestion"
    if k["prb_dl_util_pct"] >= PRB_HIGH_PCT and k["dl_thr_user_mbps"] >= THR_BAD_MBPS:
        return "high_load_ok"
    if (k["ta_p90_m"] > TA_OVERSHOOT_X_ISD * ctx["isd_m"]
            and k["sinr_avg_db"] < SINR_LOW_DB
            and (rsrp is None or rsrp >= RSRP_WEAK_DBM)):
        return "overshooting"
    if (rsrp is not None and rsrp < RSRP_WEAK_DBM) or k["bad_rsrp_pct"] >= BAD_RSRP_PCT_WEAK:
        return "coverage_weak"
    if rsrp is not None and rsrp >= RSRP_GOOD_DBM and k["sinr_avg_db"] < SINR_LOW_DB:
        return "interference_quality"
    if kk is not None and s["nr"]["bad_cov_share"] >= NR_BAD_COV_SHARE and kk < NR_CONV_LOW:
        return "weak_5g_footprint"
    if (k["rrc_user"] <= LOWDEM_USER_RATIO * peer["rrc_user"]
            and k["dl_thr_user_mbps"] >= LOWDEM_THR_RATIO * peer["dl_thr_user_mbps"]
            and k["prb_dl_util_pct"] <= peer["prb_dl_util_pct"] + LOWDEM_PRB_DELTA
            and rsrp is not None and rsrp >= peer["rsrp_avg_dbm"] - LOWDEM_RSRP_DELTA):
        return "low_demand"
    return "normal"


# KPIs that decide each class: noise is never injected into these, so the
# label stays derivable from the corrupted snapshot.
DECISIVE = {
    "normal": {"rsrp_avg_dbm", "bad_rsrp_pct", "sinr_avg_db", "prb_dl_util_pct",
               "dl_thr_user_mbps", "rrc_user", "ta_p90_m"},
    "coverage_weak": {"rsrp_avg_dbm", "bad_rsrp_pct", "ta_p90_m", "sinr_avg_db"},
    "interference_quality": {"rsrp_avg_dbm", "sinr_avg_db", "ta_p90_m"},
    "overshooting": {"rsrp_avg_dbm", "sinr_avg_db", "ta_p90_m"},
    "congestion": {"prb_dl_util_pct", "dl_thr_user_mbps"},
    "high_load_ok": {"prb_dl_util_pct", "dl_thr_user_mbps"},
    "low_demand": {"rrc_user", "dl_thr_user_mbps", "prb_dl_util_pct", "rsrp_avg_dbm"},
    "dead_or_sleeping_cell": {"availability_pct", "prb_dl_util_pct", "payload_gb_day", "rrc_user"},
    "weak_5g_footprint": {"rsrp_avg_dbm", "sinr_avg_db"},
    "sector_mapping_error": set(),
    "config_mismatch": {"rsrp_avg_dbm"},
    "insufficient_data": set(),
}
