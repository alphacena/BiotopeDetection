"""Expected flora and fauna for every mapped biotope, and potential areas.

Joins the LUBW biotope polygons with the BK50 soil map, the plant lists per
biotope type (sources.py, names.py) and the ZAK target animal tables. Plants
are checked against the soil pH under the biotope and regional GBIF records;
animals against the municipality's ZAK range. Soil units whose site fits a
specialised biotope type become candidate areas. Writes
data/species/species_map.gpkg (layers biotopes, potential).

Usage:
    python -m biotope_detection.species.species_map [--rebuild-soil]
"""

import argparse
import glob
import pathlib
import re
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

from biotope_detection import paths
from biotope_detection.species import lookup

SPECIES = paths.SPECIES_DIR
BIOTOPES = paths.BIOTOPE_DIR
SOIL_ZIPS = str(paths.DATA_DIR / "lgrb_geodaten_dBK50" / "*.zip")
SOIL_COLS = [
    "ke",
    "bod_t",
    "mat_t",
    "nutzung",
    "kalk_c",
    "ph_ln",
    "ph_wald",
    "nfk",
    "gruustawr",
    "natveg",
]
# specialised biotope types (special sites) for the candidate areas
SPECIAL = (
    "21",
    "31",
    "32",
    "331",
    "332",
    "36",
    "352",
    "354",
    "51",
    "52",
    "53",
    "54",
)


def load_soil(cache, rebuild=False):
    """Loads the BK50 soil units with derived site values, cached.

    Args:
        cache: GeoPackage cache file.
        rebuild: Recompute even if the cache exists.

    Returns:
        GeoDataFrame of soil units with R and M ranges.
    """
    if cache.exists() and not rebuild:
        return gpd.read_file(cache, layer="soil")
    frames = []
    for z in sorted(glob.glob(SOIL_ZIPS)):
        inner = next(
            n for n in zipfile.ZipFile(z).namelist() if n.endswith(".gpkg")
        )
        g = pyogrio.read_dataframe(
            f"/vsizip/{z}/{inner}", layer="bod_ke", columns=SOIL_COLS
        )
        g["district_file"] = pathlib.Path(z).stem.replace("_gpkg", "")
        frames.append(g)
        print(f"  {pathlib.Path(z).name}: {len(g)} soil units")
    s = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True), crs=frames[0].crs
    )
    for c in SOIL_COLS:
        s[c] = s[c].astype("string").str.strip()
    for col, use in (("ph_ln", "ln"), ("ph_wald", "wald")):
        r = np.array([lookup.ph_range(v) for v in s[col].fillna("")])
        for i, n in enumerate(["R_lo", "R_hi", "R_lo_l", "R_hi_l"]):
            s[f"{n}_{use}"] = r[:, i]
    m = [
        lookup.moisture(*v)
        for v in zip(
            s.bod_t.fillna(""), s.gruustawr.fillna(""), s.nfk.fillna("")
        )
    ]
    s["M_lo"], s["M_hi"], s["moisture"] = zip(*m)
    s["carbonate"] = s.kalk_c.map({"0": 0.0, "*": 0.5, "+": 1.0})
    s["natveg_n"] = pd.to_numeric(
        s.natveg.str.replace(",", "."), errors="coerce"
    )
    s["soil_id"] = np.arange(len(s))
    s.to_file(cache, layer="soil", driver="GPKG")
    return s


def type_label(c, type_names):
    """Formats a biotope code with its name, e.g. '33.43 Magerwiese'.

    Args:
        c: Biotope type code.
        type_names: Dict code -> name.
    """
    return f"{c // 100}.{c % 100:02d} {type_names.get(c, '')}".strip()


def main():
    """Builds the species map GeoPackage."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(SPECIES / "species_map.gpkg"))
    p.add_argument("--rebuild-soil", action="store_true")
    a = p.parse_args()

    print("soil map")
    soil = load_soil(SPECIES / "soil_sites.gpkg", a.rebuild_soil)
    print(f"  {len(soil)} soil units")

    print("species tables, municipalities and districts")
    sd = lookup.SpeciesData(SPECIES, soil.crs)
    gem, neigh, recorded = sd.gem, sd.neigh, sd.recorded
    sp, fl, eive = sd.sp, sd.fl, sd.eive
    zak, zak_by_type, zak_info, zak_by_gem, crosswalk = (
        sd.zak,
        sd.zak_by_type,
        sd.zak_info,
        sd.zak_by_gem,
        sd.crosswalk,
    )

    print("biotopes")
    frames = []
    for layer, kind in (
        ("Offenlandkartierung_polygon", "Offenland"),
        ("Waldbiotopkartierung_polygon", "Wald"),
    ):
        g = pyogrio.read_dataframe(
            BIOTOPES / f"{layer}.shp",
            columns=[
                "BIOTOP_NR",
                "BIOTOP",
                "BIOTOPTYP_",
                "BIOTOPTY02",
                "FLAECHE",
            ],
        )
        g["mapping"] = kind
        frames.append(g)
    bio = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True), crs=frames[0].crs
    ).to_crs(soil.crs)
    bio = bio[bio.BIOTOPTYP_.notna()].reset_index(drop=True)
    bio["code"] = bio.BIOTOPTYP_.astype(int)
    pts = gpd.GeoDataFrame(
        geometry=bio.geometry.representative_point(), crs=bio.crs
    )
    j = gpd.sjoin(
        pts, soil[["soil_id", "geometry"]], how="left", predicate="within"
    )
    bio["soil_id"] = j[~j.index.duplicated()].soil_id.reindex(bio.index)
    j = gpd.sjoin(
        pts, gem[["AGS", "GEN", "geometry"]], how="left", predicate="within"
    )
    j = j[~j.index.duplicated()]
    bio["ags"], bio["gemeinde"] = (
        j.AGS.reindex(bio.index),
        j.GEN.reindex(bio.index),
    )
    print(
        f"  {len(bio)} biotopes, {bio.soil_id.notna().mean():.1%} on the soil "
        "map, "
        f"{bio.ags.notna().mean():.1%} in a municipality"
    )

    s = soil.set_index("soil_id")
    forest = (bio.mapping == "Wald") | (bio.code // 1000 == 5)
    for n in ["R_lo", "R_hi", "R_lo_l", "R_hi_l"]:
        ln, wa = bio.soil_id.map(s[f"{n}_ln"]), bio.soil_id.map(s[f"{n}_wald"])
        bio[n] = np.where(forest, wa.fillna(ln), ln.fillna(wa))
    for n in [
        "M_lo",
        "M_hi",
        "moisture",
        "carbonate",
        "natveg_n",
        "ph_ln",
        "ph_wald",
        "bod_t",
    ]:
        bio[n] = bio.soil_id.map(s[n])

    # ---------------- flora per biotope (computed per unique profile)
    # ----------------
    def join(names):
        """Joins species names with "; "."""
        return "; ".join(names)

    bio["krs"] = bio.ags.str[:5]
    prof_cols = ["code", "R_lo_l", "R_hi_l", "krs"]
    bio["flora_id"] = (
        bio[prof_cols]
        .round(2)
        .groupby(prof_cols, dropna=False, sort=False)
        .ngroup()
    )
    profiles = bio.drop_duplicates("flora_id")
    print(f"  flora: {len(profiles)} unique type/pH/district profiles")
    agg, flora_rows = {}, []
    for r in profiles.itertuples():
        res, level = sd.flora(
            r.code,
            r.R_lo_l,
            r.R_hi_l,
            r.krs if isinstance(r.krs, str) else None,
        )
        ok = [n for n, st in res.items() if st in ("fit", "unrated")]
        agg[r.flora_id] = dict(
            n_flora_type=len(res),
            n_flora=len(ok),
            flora=join(ok),
            flora_level=level,
        )
        flora_rows += [(r.flora_id, n, st) for n, st in res.items()]
    bio = bio.join(pd.DataFrame.from_dict(agg, orient="index"), on="flora_id")
    flora_profiles = pd.DataFrame(
        flora_rows, columns=["flora_id", "species", "status"]
    )

    # ---------------- fauna per biotope ----------------
    r_mid = (bio.R_lo + bio.R_hi) / 2
    sites = list(
        zip(
            bio.carbonate.fillna(0).astype(float),
            r_mid.astype(float),
            bio.M_lo.astype(float),
            bio.M_hi.astype(float),
        )
    )
    bio["zak_types"] = [
        " ".join(lookup.zak_types(c, st, crosswalk))
        for c, st in zip(bio.code, sites)
    ]
    fkey = bio.zak_types + "|" + bio.ags.fillna("")
    bio["fauna_id"] = pd.factorize(fkey)[0]
    fau, fauna_rows = {}, []
    for r in bio.drop_duplicates("fauna_id").itertuples():
        cand = (
            set().union(
                *(zak_by_type.get(t, set()) for t in r.zak_types.split())
            )
            if r.zak_types
            else set()
        )
        if isinstance(r.ags, str):
            cand &= zak_by_gem.get(r.ags, set())
        names = sorted(cand)
        groups = zak_info.reindex(names).ARTENGRUPPE.value_counts()
        fauna_rows += [(r.fauna_id, n) for n in names]
        fau[r.fauna_id] = dict(
            n_fauna=len(names),
            fauna=join(names),
            fauna_groups=", ".join(f"{g} {k}" for g, k in groups.items()),
            n_fauna_LA=int((zak_info.reindex(names).STATUS == "LA").sum()),
        )
    bio = bio.join(pd.DataFrame.from_dict(fau, orient="index"), on="fauna_id")
    fauna_profiles = pd.DataFrame(
        fauna_rows, columns=["fauna_id", "species"]
    ).join(zak_info, on="species")
    print(
        f"  fauna: {bio.fauna_id.nunique()} unique habitat/municipality "
        "profiles"
    )

    # ---------------- potential areas on the soil map ----------------
    print("potential areas")
    rated = fl.merge(eive, left_on="species", right_index=True)
    rated = rated[rated.R.notna() & rated.M.notna()]
    comm = rated.groupby("code").agg(
        R=("R", "median"), M=("M", "median"), n=("species", "nunique")
    )
    comm = comm[
        (comm.n >= 6) & ~comm.index.astype(str).str.startswith(lookup.WATER)
    ]
    pt = gpd.GeoDataFrame(
        soil[["soil_id"]],
        geometry=soil.geometry.representative_point(),
        crs=soil.crs,
    )
    pj = gpd.sjoin(pt, gem[["AGS", "geometry"]], how="left", predicate="within")
    soil["ags"] = pj[~pj.index.duplicated()].AGS.reindex(soil.index)
    mapped = bio.groupby(
        "soil_id"
    ).FLAECHE.sum()  # ha, biotopes by representative point
    soil["area_ha"] = soil.geometry.area / 1e4
    soil["mapped_share"] = (
        soil.soil_id.map(mapped).fillna(0) / soil.area_ha
    ).clip(0, 1)

    type_names = (
        pd.read_csv(SPECIES / "biotope_type_names.csv")
        .set_index("code")
        .name.to_dict()
    )
    sp_of_type = rated.groupby("code").species.agg(set).to_dict()
    sp_tab = rated.drop_duplicates("species").set_index("species")
    la = set(zak_info.index[zak_info.STATUS == "LA"])
    cR, cM, cc = comm.R.to_numpy(), comm.M.to_numpy(), comm.index.to_numpy()
    is_forest_t = cc // 1000 == 5
    is_special_t = np.array([str(c).startswith(SPECIAL) for c in cc])
    cache, pot_rows = {}, []
    for r in soil.itertuples():
        use = r.nutzung if isinstance(r.nutzung, str) else ""
        forest_ok, open_ok = (
            "Wald" in use or not use,
            bool(re.search(r"LN|Grünland|Acker|Heide|Weide", use)) or not use,
        )
        wald = not open_ok
        r_lo, r_hi = (
            (r.R_lo_l_wald, r.R_hi_l_wald)
            if wald
            else (r.R_lo_l_ln, r.R_hi_l_ln)
        )
        if np.isnan(r_lo):
            r_lo, r_hi = (
                (r.R_lo_l_ln, r.R_hi_l_ln)
                if wald
                else (r.R_lo_l_wald, r.R_hi_l_wald)
            )
        krs_key = r.ags[:5] if isinstance(r.ags, str) else None
        k = (
            None if np.isnan(r_lo) else round(r_lo, 2),
            None if np.isnan(r_hi) else round(r_hi, 2),
            r.M_lo,
            r.M_hi,
            krs_key,
            None if np.isnan(r.carbonate) else round(r.carbonate, 1),
            forest_ok,
            open_ok,
        )
        if k not in cache:
            if np.isnan(r_lo) or np.isnan(r.M_lo):
                cache[k] = (np.nan, 0, "", 0, "", "")
            else:
                # a type fits when its median species optimum lies inside the
                # unit's site range
                fit = (
                    (cR >= r_lo)
                    & (cR <= r_hi)
                    & (cM >= r.M_lo)
                    & (cM <= r.M_hi)
                )
                fit &= np.where(is_forest_t, forest_ok, open_ok)
                mid_r, mid_m = (r_lo + r_hi) / 2, (r.M_lo + r.M_hi) / 2
                dist = np.abs(cR - mid_r) / max(r_hi - r_lo, 1) + np.abs(
                    cM - mid_m
                ) / max(r.M_hi - r.M_lo, 1)
                order = [i for i in np.argsort(dist) if fit[i]]
                types = [int(cc[i]) for i in order]
                special = [int(cc[i]) for i in order if is_special_t[i]]
                # plants of the fitting types whose own niche fits the site and
                # that occur in the region
                region = neigh.get(krs_key, set())
                n_fit = 0
                for name in (
                    set().union(*(sp_of_type[c] for c in types))
                    if types
                    else ()
                ):
                    e = sp_tab.loc[name]
                    if not (
                        lookup.overlaps(
                            e.R, lookup.tolerance(e.R_nw), r_lo, r_hi
                        )
                        and lookup.overlaps(
                            e.M, lookup.tolerance(e.M_nw), r.M_lo, r.M_hi
                        )
                    ):
                        continue
                    if (
                        (e.n_bw or 0) >= lookup.REGION_MIN_RECORDS
                        and region
                        and not (recorded.get(e.gbif_key, set()) & region)
                    ):
                        continue
                    n_fit += 1
                site = (
                    0 if np.isnan(r.carbonate) else r.carbonate,
                    mid_r,
                    r.M_lo,
                    r.M_hi,
                )
                zt = sorted(
                    {
                        t
                        for c in types
                        for t in lookup.zak_types(c, site, crosswalk)
                    }
                )
                cache[k] = (
                    n_fit,
                    len(types),
                    "; ".join(type_label(c, type_names) for c in types[:8]),
                    len(special),
                    "; ".join(type_label(c, type_names) for c in special[:5]),
                    " ".join(zt),
                )
        n_fit, n_types, top, n_special, top_special, zt = cache[k]
        fauna = (
            set().union(*(zak_by_type.get(t, set()) for t in zt.split()))
            if zt
            else set()
        )
        if isinstance(r.ags, str):
            fauna &= zak_by_gem.get(r.ags, set())
        pot_rows.append(
            (
                n_fit,
                n_types,
                top,
                n_special,
                top_special,
                len(fauna),
                len(fauna & la),
            )
        )
    pot = pd.DataFrame(
        pot_rows,
        index=soil.index,
        columns=[
            "n_flora_potential",
            "n_potential_types",
            "potential_types",
            "n_special_types",
            "special_types",
            "n_fauna_potential",
            "n_fauna_potential_LA",
        ],
    )
    soil = soil.join(pot)
    # candidate areas: rated special site for natural vegetation (NATVEG >= 3),
    # at least one fitting
    # specialised biotope type (bogs, fens, wet/litter meadows, heaths and dry
    # grassland, rocks,
    # special forests), little of it mapped as biotope yet
    nat = soil.natveg_n.fillna(0)
    soil["candidate_score"] = np.where(
        (nat >= 3) & (soil.n_special_types > 0),
        (nat / 4)
        * (1 - soil.mapped_share)
        * np.minimum(1, soil.n_special_types / 3),
        0,
    ).round(3)

    # ---------------- write ----------------
    out = pathlib.Path(a.out)
    out.unlink(missing_ok=True)
    keep = [
        "BIOTOP_NR",
        "BIOTOP",
        "code",
        "BIOTOPTY02",
        "mapping",
        "FLAECHE",
        "gemeinde",
        "ags",
        "ph_ln",
        "ph_wald",
        "R_lo",
        "R_hi",
        "moisture",
        "M_lo",
        "M_hi",
        "carbonate",
        "bod_t",
        "natveg_n",
        "n_flora_type",
        "n_flora",
        "flora_level",
        "flora",
        "flora_id",
        "zak_types",
        "n_fauna",
        "n_fauna_LA",
        "fauna_groups",
        "fauna",
        "fauna_id",
        "geometry",
    ]
    b = bio[keep].copy()
    b["code"] = b.code.map(lambda c: f"{c // 100}.{c % 100:02d}")
    b.to_file(out, layer="biotopes", driver="GPKG")
    pk = [
        "soil_id",
        "ke",
        "bod_t",
        "mat_t",
        "nutzung",
        "ph_ln",
        "ph_wald",
        "moisture",
        "carbonate",
        "natveg_n",
        "area_ha",
        "mapped_share",
        "n_potential_types",
        "potential_types",
        "n_special_types",
        "special_types",
        "n_flora_potential",
        "n_fauna_potential",
        "n_fauna_potential_LA",
        "candidate_score",
        "geometry",
    ]
    pot_out = soil[pk].copy()
    pot_out["geometry"] = pot_out.geometry.simplify(
        5
    )  # 1:50 000 map: 5 m is far below its accuracy
    pot_out.to_file(out, layer="potential", driver="GPKG")
    pyogrio.write_dataframe(
        flora_profiles, out, layer="flora_profiles", driver="GPKG"
    )
    pyogrio.write_dataframe(
        fauna_profiles, out, layer="fauna_profiles", driver="GPKG"
    )
    ft = fl.merge(
        sp[["accepted", "family", "M", "R", "N", "L", "T", "n_bw"]],
        left_on="species",
        right_index=True,
    )
    ft["code"] = ft.code.map(lambda c: f"{c // 100}.{c % 100:02d}")
    pyogrio.write_dataframe(ft, out, layer="flora_types", driver="GPKG")
    zt = zak.rename(
        columns={
            "HABITATSTRUKTURTYPEN_KUERZEL": "zak_type",
            "HABITATSTRUKTURTYPEN": "zak_type_name",
        }
    )
    pyogrio.write_dataframe(
        zt.drop(columns=["name"]), out, layer="fauna_types", driver="GPKG"
    )
    print(
        f"-> {out}: {len(b)} biotopes (median {b.n_flora.median():.0f} plants, "
        f"{b.n_fauna.median():.0f} "
        f"target animals), {len(soil)} soil units"
    )


if __name__ == "__main__":
    main()
