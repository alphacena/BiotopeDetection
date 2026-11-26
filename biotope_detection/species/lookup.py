"""Expected species: shared logic and the point lookup used by the viewer.

SpeciesData loads the species tables (data/species) and returns, for a
biotope type and a site, the characteristic plants (checked against soil pH
and regional GBIF records) and the ZAK target animals of the municipality.
PointLookup.at() answers "what can live here" for a model label at a point:
it ranks the candidate biotope types of the label by prior x soil fit and
returns the species of the best one.
"""

import functools
import json
import pathlib
import re
import threading
import urllib.request

import numpy as np
import pandas as pd
import pyogrio
from shapely import STRtree
from shapely.geometry import Point

from biotope_detection import paths

SPECIES = paths.SPECIES_DIR
BIOTOPES = paths.BIOTOPE_DIR


def vg250(species_dir):
    """Builds the GDAL path of the VG250 GeoPackage inside its zip.

    Args:
        species_dir: Species data folder.

    Returns:
        /vsizip/ path.
    """
    zip_path = pathlib.Path(species_dir) / "vg250" / "vg250.zip"
    return f"/vsizip/{zip_path}/vg250_ebenen_0101/DE_VG250.gpkg"


PH = {
    "8": (7.0, 8.0),
    "7": (6.8, 7.2),
    "6b": (6.5, 7.0),
    "6a": (6.0, 6.5),
    "5": (5.0, 6.0),
    "4": (4.0, 5.0),
    "3": (3.0, 4.0),
    "2": (2.5, 3.0),
}
NFK_M = {
    "1": (1.5, 3.5),
    "2": (2.5, 4.5),
    "3": (3.5, 5.5),
    "4": (4.0, 6.0),
    "5": (4.5, 6.5),
}
# biotope code prefixes: waters (no R, no M check) and inherently wet types (no
# M check)
WATER = ("11", "12", "13", "341", "342", "343")
WET = WATER + (
    "31",
    "32",
    "331",
    "332",
    "333",
    "34",
    "354",
    "361",
    "423",
    "424",
    "51",
    "52",
)
REGION_MIN_RECORDS = 50

# land use source ids (annotations.CLASSES) -> candidate biotope codes (weight)
# and extra ZAK types;
# biotope source ids (100 + BIOTOPTY01) get the mapped types of their group
# instead
FOREST = {5200: 1, 5300: 1, 5400: 1, 5500: 4, 5600: 3, 5700: 2}
LANDUSE = {
    1: ("Acker", {}, "D4.1 D4.2:calc D4.3:acid"),
    2: ("Grünland", {3341: 1}, ""),
    3: ("Streuobstwiese", {3343: 1}, "D3.1:dry D3.2 D6.3"),
    4: ("Streuobstacker", {}, "D4.1 D6.3"),
    5: ("Gartenland", {}, "F1 D6.3"),
    6: ("Weingarten", {}, "D4.5.1 B1.8"),
    7: ("Obstplantage", {}, "D6.3"),
    8: ("Brachland", {3343: 1}, "D4.5.2 D5.1"),
    9: ("Landwirtschaft", {3341: 1}, "D4.1"),
    10: ("Laubwald", {k: v for k, v in FOREST.items() if k != 5700}, ""),
    11: ("Nadelwald", {5700: 1}, ""),
    12: ("Mischwald", FOREST, ""),
    13: ("Wald", FOREST, ""),
    14: ("Gehölz", {4110: 1, 4120: 1}, ""),
    15: ("Heide", {3620: 1, 3630: 1, 3640: 1, 3650: 1}, ""),
    16: ("Moor", {3110: 1, 3120: 1, 3130: 1}, ""),
    17: ("Sumpf", {3230: 1, 3450: 1, 3460: 1}, ""),
    18: ("Unland", {}, "D5.1 B1.5"),
    19: ("Gewässer", {1200: 1, 1300: 1}, ""),
    20: ("Siedlung", {}, "F1"),
    21: ("Industrie/Gewerbe", {}, "F1"),
    22: ("Sport/Freizeit", {}, "F1"),
    23: ("Verkehr", {}, ""),
    24: ("Kleingewässer", {1320: 1}, ""),
}


# weight of a source id within a label (default 1): minor parts of merged labels
# count less
SOURCE_WEIGHT = {
    8: 0.2,
    18: 0.1,
    24: 0.3,
    112: 0.3,
    113: 0.3,
    133: 0.15,
    134: 0.15,
}
# soil never rules a type out completely: the model label is the stronger
# evidence
MIN_FIT = 0.05
# names of group codes XX00 (forest mapping, unspecific records)
GROUP_NAMES = {
    11: "Quellen",
    12: "Fließgewässer",
    13: "Stillgewässer",
    21: "Offene Felsbildungen, Steilwände, Block- und Geröllhalden",
    22: "Geomorphologische Sonderformen",
    23: "Hohlwege, Steinriegel, Trockenmauern",
    31: "Hoch- und Übergangsmoore",
    32: "Waldfreie Niedermoore und Sümpfe",
    33: "Wiesen und Weiden",
    34: "Röhrichte, Riede, Gewässer- und Quellflurvegetation",
    35: "Säume, Hochstaudenfluren, Ruderalvegetation",
    36: "Heiden, Mager-, Sand- und Trockenrasen",
    41: "Feldgehölze und Feldhecken",
    42: "Gebüsche",
    43: "Gestrüpp",
    45: "Baumbestände und Waldränder",
    51: "Moorwälder",
    52: "Bruch-, Sumpf- und Auwälder",
    53: "Wälder trockenwarmer Standorte",
    54: "Schlucht-, Blockhalden- und Hangschuttwälder",
    55: "Buchenwälder",
    56: "Eichen- und Hainbuchen-Eichen-Wälder mittlerer Standorte",
    57: "Nadelwälder",
    58: "Sukzessionswälder",
    59: "Naturferne Waldbestände",
}


def ph_to_r(ph):
    """Converts a soil pH to the EIVE reaction value R (0..10).

    Args:
        ph: pH value.

    Returns:
        R value.
    """
    return float(np.clip((ph - 3.3) / 0.48, 0, 10))


def ph_classes(s):
    """Returns the pH ranges of the BK50 class keys in a string.

    Args:
        s: Class keys separated by spaces or commas.

    Returns:
        List of (pH lo, pH hi) of the known keys.
    """
    return [PH[c] for c in re.split(r"[ ,]+", s.strip()) if c in PH]


def ph_range(code):
    """Converts a BK50 pH key like '8,6a/(5)' to EIVE R ranges.

    Args:
        code: BK50 pH key.

    Returns:
        Tuple (lo, hi, lo incl. local values, hi incl. local values); NaN if
        unknown.
    """
    if not isinstance(code, str) or not code.strip() or code.strip() in "-–":
        return (np.nan,) * 4
    top = code.split("/")[0]
    local = re.findall(r"\(([^)]*)\)", top) + re.findall(
        r"\(([^)]*)\)", code.split("/")[1] if "/" in code else ""
    )
    main = re.sub(r"\([^)]*\)", "", top)
    m = ph_classes(main) or ph_classes(" ".join(local))
    if not m:
        return (np.nan,) * 4
    lo, hi = min(r[0] for r in m), max(r[1] for r in m)
    ext = m + ph_classes(",".join(local))
    lo_l, hi_l = min(r[0] for r in ext), max(r[1] for r in ext)
    return ph_to_r(lo), ph_to_r(hi), ph_to_r(lo_l), ph_to_r(hi_l)


def moisture(bod_t, gruustawr, nfk):
    """Estimates the EIVE moisture range of a soil unit.

    Args:
        bod_t: Soil type text.
        gruustawr: Ground and perched water key.
        nfk: Usable field capacity key.

    Returns:
        Tuple (M lo, M hi, moisture class name).
    """
    t = (bod_t or "").lower()
    w = re.findall(r"\d", gruustawr or "")
    if re.search(r"moor(?!gley)|niedermoor|hochmoor|anmoor", t):
        return 7.0, 10.0, "nass (Moor)"
    if re.search(r"(?<!pseudo)(?<!stagno)gley", t) or "1" in w:
        return 6.0, 8.5, "feucht-nass (Grundwasser)"
    if "2" in w:
        return 5.5, 7.5, "feucht (zeitweise Grundwasser)"
    if "pseudogley" in t or "stagnogley" in t or "3" in w or "4" in w:
        return 4.5, 7.0, "wechselfeucht (Stauwasser)"
    k = re.findall(r"[1-5]", nfk or "")
    if not k:
        return np.nan, np.nan, "unbekannt"
    lo, hi = NFK_M[min(k)][0], NFK_M[max(k)][1]
    label = {
        "1": "trocken",
        "2": "mäßig trocken",
        "3": "frisch",
        "4": "frisch",
        "5": "frisch-feucht",
    }[min(k)]
    return lo, hi, label


def tolerance(nw):
    """Returns the half niche width used for matching (0.75..2).

    Args:
        nw: EIVE niche width; NaN counts as 4.
    """
    return np.clip(np.nan_to_num(nw, nan=4.0) / 4, 0.75, 2.0)


def overlaps(opt, tol, lo, hi):
    """Checks whether optimum +- tolerance overlaps [lo, hi].

    Args:
        opt: Species optimum.
        tol: Tolerance.
        lo: Site range minimum.
        hi: Site range maximum.

    Returns:
        Bool (array).
    """
    return (opt + tol >= lo) & (opt - tol <= hi)


def zak_select(entries, site):
    """Selects ZAK habitat types from crosswalk entries by site.

    Args:
        entries: Entries like 'B1.3:calc'.
        site: Tuple (carbonate 0..1, mid R, M lo, M hi); NaN = unknown.

    Returns:
        List of ZAK habitat type codes.
    """
    carb, r_mid, m_lo, m_hi = site
    known = not np.isnan(r_mid)
    calc = (carb >= 0.5) or (known and r_mid >= 6.0)
    out = []
    for e in entries:
        t, _, cond = e.partition(":")
        ok = {
            "": True,
            "calc": calc or not known,
            "acid": (not calc) or not known,
            "dry": np.isnan(m_hi) or m_hi <= 4.5,
            "wet": np.isnan(m_lo) or m_lo >= 5.5,
        }[cond]
        if ok:
            out.append(t)
    return out


def crosswalk_entries(code, crosswalk):
    """Finds the crosswalk entries of a biotope code (longest prefix).

    Args:
        code: Biotope type code.
        crosswalk: Dict prefix -> entries.

    Returns:
        List of entries.
    """
    s = str(int(code))
    for n in range(len(s), 0, -1):
        if s[:n] in crosswalk:
            return crosswalk[s[:n]]
    return []


def zak_types(code, site, crosswalk):
    """Returns the ZAK habitat types of a biotope code for a site.

    Args:
        code: Biotope type code.
        site: Tuple (carbonate, mid R, M lo, M hi).
        crosswalk: Dict prefix -> entries.

    Returns:
        List of ZAK habitat type codes.
    """
    return zak_select(crosswalk_entries(code, crosswalk), site)


def gadm_districts(krs, species_dir=SPECIES):
    """Maps GADM level-2 ids (GBIF) to VG250 district keys.

    Args:
        krs: VG250 district table.
        species_dir: Species data folder (holds the GADM cache).

    Returns:
        Dict GADM id -> first 5 digits of the AGS.
    """
    cache = pathlib.Path(species_dir) / "gadm_bw.json"
    if not cache.exists():
        req = urllib.request.Request(
            "https://api.gbif.org/v1/geocode/gadm/DEU.1_1/subdivisions",
            headers={"User-Agent": "BiotopeDetection"},
        )
        cache.write_text(
            urllib.request.urlopen(req, timeout=60).read().decode()
        )
    out = {}
    for d in json.loads(cache.read_text()):
        name, city = d["name"], d["name"].endswith("(Stadtkreis)")
        base = name.replace(" (Stadtkreis)", "")
        cand = krs[krs.GEN == base]
        if len(cand) > 1:
            cand = cand[
                cand.BEZ.str.contains("Stadtkreis" if city else "Landkreis")
            ]
        if len(cand) == 1:
            out[d["id"]] = cand.AGS.iloc[0][:5]
    return out


def fmt_code(c):
    """Formats a biotope code like 3343 as '33.43'.

    Args:
        c: Biotope type code.
    """
    return f"{c // 100}.{c % 100:02d}"


class SpeciesData:
    """Species tables, municipalities and districts (EPSG:25832)."""

    def __init__(self, species_dir=SPECIES, crs="EPSG:25832"):
        """Loads all tables.

        Args:
            species_dir: Species data folder.
            crs: CRS of the municipality geometries.
        """
        d = pathlib.Path(species_dir)
        self.gem = pyogrio.read_dataframe(
            vg250(d),
            layer="vg250_gem",
            where="SN_L='08' AND GF=4",
            columns=["AGS", "GEN"],
        ).to_crs(crs)
        self.krs = pyogrio.read_dataframe(
            vg250(d),
            layer="vg250_krs",
            where="SN_L='08' AND GF=4",
            columns=["AGS", "GEN", "BEZ"],
        ).to_crs(crs)
        krs = self.krs
        self.neigh = {
            r.AGS[:5]: set(krs[krs.touches(r.geometry)].AGS.str[:5])
            | {r.AGS[:5]}
            for r in krs.itertuples()
        }
        gadm = gadm_districts(krs, d)

        sp = pd.read_csv(d / "species.csv")
        self.sp = sp[sp.keep == 1].set_index("name")
        dist = pd.read_csv(d / "species_districts.csv")
        dist["krs"] = dist.gid.map(gadm)
        self.recorded = (
            dist[dist.n > 0]
            .groupby("gbif_key")
            .krs.agg(lambda k: set(k.dropna()))
            .to_dict()
        )
        fl = pd.read_csv(d / "species_biotope.csv")
        self.fl = fl[
            fl.species.isin(self.sp.index)
            & (fl.species.map(self.sp.kingdom) == "Plantae")
        ]
        self.by_code = (
            self.fl.groupby("code")
            .species.agg(lambda s: sorted(set(s)))
            .to_dict()
        )
        self.eive = self.sp[["M", "M_nw", "R", "R_nw", "gbif_key", "n_bw"]]
        names = pd.read_csv(d / "biotope_type_names.csv")
        self.type_names = dict(zip(names.code, names.name))

        zak = pd.read_excel(
            d / "zak" / "ZAK_Arten_Habitatstrukturtypen.xlsx",
            sheet_name="HABITATZUORDNUNG",
        )
        zak["name"] = zak["WISSENSCHAFTLICHER NAME"].str.strip()
        self.zak = zak
        self.zak_by_type = (
            zak.groupby("HABITATSTRUKTURTYPEN_KUERZEL").name.agg(set).to_dict()
        )
        self.zak_type_names = dict(
            zip(
                zak.HABITATSTRUKTURTYPEN_KUERZEL,
                zak.HABITATSTRUKTURTYPEN.str.split().str.join(" "),
            )
        )
        self.zak_info = zak.drop_duplicates("name").set_index("name")[
            ["DEUTSCHER NAME", "ARTENGRUPPE", "STATUS"]
        ]
        compact = (
            d / "zak" / "zak_gemeinde.csv"
        )  # the 26 MB spreadsheet takes ~30 s to read
        if not compact.exists():
            zg = pd.read_excel(
                d / "zak" / "ZAK_Arten_Gemeinde.xlsx",
                usecols=["WISSENSCHAFTLICHER NAME", "GEMEINDE_NR"],
            )
            zg["ags"] = zg.GEMEINDE_NR.astype("Int64").astype(str).str.zfill(8)
            zg["species"] = zg["WISSENSCHAFTLICHER NAME"].str.strip()
            zg[["ags", "species"]].drop_duplicates().to_csv(
                compact, index=False
            )
        zg = pd.read_csv(compact, dtype=str)
        self.zak_by_gem = zg.groupby("ags").species.agg(set).to_dict()
        cw = pd.read_csv(d / "biotope_zak_crosswalk.csv", dtype=str)
        self.crosswalk = {r.prefix: r.zak.split() for r in cw.itertuples()}

    def type_list(self, c):
        """Lists the characteristic plants of a biotope type.

        Args:
            c: Biotope type code.

        Returns:
            Tuple (sorted species, level "type", "group" or "none").
        """
        by_code = self.by_code
        typical = set(by_code.get(c, [])) | (
            set(by_code.get(c // 10 * 10, [])) if c % 10 else set()
        )
        if typical:
            return sorted(typical), "type"
        # Group code (forest mapping, unspecific records): whole group.
        if c % 100 == 0:
            return sorted(
                {
                    x
                    for k, v in by_code.items()
                    if k // 100 == c // 100
                    for x in v
                }
            ), "group"
        if c % 10 == 0:
            return sorted(
                {x for k, v in by_code.items() if k // 10 == c // 10 for x in v}
            ), "group"
        return [], "none"

    def regional(self, name, krs_key):
        """Checks the regional occurrence of a species.

        Args:
            name: Species name.
            krs_key: District key.

        Returns:
            False if the species is well recorded in BW but not in the district
            or its neighbours.
        """
        e = self.eive.loc[name]
        region = self.neigh.get(krs_key, set())
        if (e.n_bw or 0) >= REGION_MIN_RECORDS and region:
            return bool(self.recorded.get(e.gbif_key, set()) & region)
        return True

    def flora(self, c, r_lo, r_hi, krs_key):
        """Rates the characteristic plants of a type for a site.

        Args:
            c: Biotope type code.
            r_lo: Site reaction minimum (EIVE R).
            r_hi: Site reaction maximum.
            krs_key: District key.

        Returns:
            Tuple ({species: status}, level).
        """
        names, level = self.type_list(c)
        check_r = not str(c).startswith(WATER) and not np.isnan(r_lo)
        res = {}
        for name in names:
            e = self.eive.loc[name]
            if np.isnan(e.R):
                status = "unrated"
            elif check_r and not overlaps(
                e.R,
                np.clip(np.nan_to_num(e.R_nw, nan=4.0) / 2, 1, 3),
                r_lo,
                r_hi,
            ):
                status = "pH mismatch"
            else:
                status = "fit"
            if not self.regional(name, krs_key):
                status = "not recorded in region"
            res[name] = status
        return res, level

    def fauna(self, types, ags):
        """Lists the ZAK target species of habitat types in a municipality.

        Args:
            types: ZAK habitat type codes.
            ags: Municipality key, or None for no range filter.

        Returns:
            Sorted species names.
        """
        cand = (
            set().union(*(self.zak_by_type.get(t, set()) for t in types))
            if types
            else set()
        )
        if isinstance(ags, str):
            cand &= self.zak_by_gem.get(ags, set())
        return sorted(cand)

    @functools.lru_cache(maxsize=None)  # noqa: B019 (one instance per process)
    def community(self, c):
        """Returns median EIVE R and M of a type's plants (NaN if < 6 rated).

        Args:
            c: Biotope type code.
        """
        names, _ = self.type_list(c)
        e = self.eive.reindex(names).dropna(subset=["R", "M"])
        if len(e) < 6:
            return np.nan, np.nan
        return float(e.R.median()), float(e.M.median())


def add_candidate(merged, key, name, w, extra):
    """Adds one candidate type, summing weights of duplicates.

    Args:
        merged: Dict key -> (name, weight, extra), updated in place.
        key: Biotope type code or land use name.
        name: Display name, None for coded types.
        w: Weight.
        extra: Extra ZAK entries.
    """
    old = merged.get(key)
    merged[key] = (
        name,
        (old[1] if old else 0) + w,
        sorted(set((old[2] if old else []) + extra)),
    )


class PointLookup:
    """Expected species at a point for a model label; lazy and thread safe."""

    def __init__(self, labels, species_dir=SPECIES):
        """Initialises the lookup without loading data.

        Args:
            labels: annotations.LABELS.
            species_dir: Species data folder.
        """
        self.labels = (
            labels  # annotations.LABELS: (label, name, source ids, color)
        )
        self.dir = pathlib.Path(species_dir)
        self.lock = threading.Lock()
        self.data = None
        self.error = None

    def ready(self):
        """Returns True once the data is loaded."""
        return self.data is not None

    def load(self):
        """Loads the species data; stores the error instead of raising."""
        with self.lock:
            if self.data is not None or self.error:
                return
            try:
                soil = self.dir / "soil_sites.gpkg"
                if not soil.exists():
                    raise FileNotFoundError(
                        f"{soil} missing: run python species_map.py first"
                    )
                sd = SpeciesData(self.dir)
                self.gem_tree = STRtree(sd.gem.geometry.values)
                self.priors = self.group_priors()
                self.data = sd
            except Exception as e:  # shown in the page instead of the species
                self.error = f"{type(e).__name__}: {e}"

    def group_priors(self):
        """Computes the area share of each biotope type per group, cached.

        Returns:
            Dict BIOTOPTY01 -> {code: area share}.
        """
        cache = self.dir / "group_types.csv"
        if not cache.exists():
            frames = [
                pyogrio.read_dataframe(
                    BIOTOPES / f"{layer}.shp",
                    read_geometry=False,
                    columns=["BIOTOPTY01", "BIOTOPTYP_", "FLAECHE"],
                )
                for layer in (
                    "Offenlandkartierung_polygon",
                    "Waldbiotopkartierung_polygon",
                )
            ]
            g = pd.concat(frames).dropna()
            a = (
                g.groupby(["BIOTOPTY01", "BIOTOPTYP_"])
                .FLAECHE.sum()
                .reset_index()
            )
            a.columns = ["group", "code", "ha"]
            a["share"] = a.ha / a.groupby("group").ha.transform("sum")
            a[["group", "code", "share"]].astype(
                {"group": int, "code": int}
            ).to_csv(cache, index=False)
        a = pd.read_csv(cache)
        a = a[
            a.share >= 0.005
        ]  # rare codes in a group (misassigned records) are not candidates
        return {g: dict(zip(t.code, t.share)) for g, t in a.groupby("group")}

    def candidates(self, label):
        """Lists the candidate biotope types of a model label.

        Args:
            label: Training label.

        Returns:
            List of (code or None, name, weight, extra ZAK entries).
        """
        merged = {}
        for sid in self.labels[label][2]:
            sw = SOURCE_WEIGHT.get(sid, 1.0)
            if sid >= 100:
                for c, w in self.priors.get(sid - 100, {}).items():
                    self._add_candidate(merged, int(c), None, sw * w, [])
            elif sid in LANDUSE:
                name, codes, extra = LANDUSE[sid]
                total = sum(codes.values()) or 1
                for c, w in codes.items():
                    self._add_candidate(
                        merged, c, None, sw * w / total, extra.split()
                    )
                if not codes:
                    self._add_candidate(merged, name, name, sw, extra.split())
        return [
            (k if isinstance(k, int) else None, nm, w, ex)
            for k, (nm, w, ex) in merged.items()
        ]

    def _add_candidate(self, merged, key, name, w, extra):
        """Adds the candidates of one source id.

        A group code shares its weight among its detailed types.

        Args:
            merged: Dict key -> (name, weight, extra), updated in place.
            key: Biotope type code (int) or land use name.
            name: Display name, None for coded types.
            w: Weight.
            extra: Extra ZAK entries.
        """
        parts = self.detailed(key) if isinstance(key, int) else []
        if len(parts) > 1:
            for c in parts:
                add_candidate(merged, c, name, w / len(parts), extra)
        else:
            add_candidate(merged, key, name, w, extra)

    def _soil_fit(self, c, r_lo, r_hi, m_lo, m_hi):
        """Rates how well a type's plants fit the soil.

        Args:
            c: Biotope type code or None.
            r_lo: Lowest soil reaction (EIVE R).
            r_hi: Highest soil reaction.
            m_lo: Lowest moisture (EIVE M).
            m_hi: Highest moisture.

        Returns:
            Fit in [MIN_FIT, 1], None if unknown.
        """
        if c is None or np.isnan(r_lo):
            return None
        cr, cm = self.data.community(c)
        if np.isnan(cr):
            return None
        dr = max(0.0, r_lo - cr, cr - r_hi)
        dm = 0.0 if np.isnan(m_lo) else max(0.0, m_lo - cm, cm - m_hi)
        return max(MIN_FIT, float(np.exp(-0.5 * (dr**2 + (dm / 2) ** 2))))

    @functools.lru_cache(maxsize=None)  # noqa: B019 (one instance per process)
    def detailed(self, c):
        """Splits a group code XX00 into detailed types with a plant community.

        Args:
            c: Biotope type code.

        Returns:
            List of codes; [c] if not a group or nothing to split.
        """
        if c % 100:
            return [c]
        sd = self.data
        kids = sorted(
            {
                k // 10 * 10 if (k // 10 * 10) in sd.by_code else k
                for k in sd.by_code
                if k // 100 == c // 100 and k != c
            }
        )
        kids = [k for k in kids if not np.isnan(sd.community(k)[0])]
        return kids or [c]

    def site(self, e, n):
        """Returns the soil unit at a point, or None.

        Args:
            e: Easting in m.
            n: Northing in m.
        """
        g = pyogrio.read_dataframe(
            self.dir / "soil_sites.gpkg",
            layer="soil",
            bbox=(e - 1, n - 1, e + 1, n + 1),
        )
        g = g[g.geometry.contains(Point(e, n))] if len(g) > 1 else g
        return g.iloc[0] if len(g) else None

    def municipality(self, e, n):
        """Returns (AGS, name) of the municipality at a point.

        Args:
            e: Easting in m.
            n: Northing in m.
        """
        idx = self.gem_tree.query(Point(e, n), predicate="within")
        if not len(idx):
            return None, None
        r = self.data.gem.iloc[int(idx[0])]
        return r.AGS, r.GEN

    def at(self, e, n, label, forest_hint=None):
        """Returns the expected species for a label at a point.

        Args:
            e: Easting in m (EPSG:25832).
            n: Northing in m.
            label: Training label shown at the point.
            forest_hint: Optional hint that the point is forest.

        Returns:
            Dict with site, best biotope type, plants, animals and alternatives,
            or an error/note.
        """
        if self.data is None:
            self.load()
        if self.error:
            return {"error": self.error}
        sd = self.data
        if label <= 0:
            return {"label": label, "note": "background: no label"}
        s = self.site(e, n)
        ags, gem_name = self.municipality(e, n)
        krs_key = ags[:5] if ags else None
        cands = self.candidates(label)
        forest_label = any(
            sid in (10, 11, 12, 13, 111, 131, 132, 133, 134)
            for sid in self.labels[label][2]
        )
        if s is not None:
            use_wald = forest_label or forest_hint
            pre = "wald" if use_wald else "ln"
            other = "ln" if use_wald else "wald"
            r_lo, r_hi = s[f"R_lo_l_{pre}"], s[f"R_hi_l_{pre}"]
            if np.isnan(r_lo):
                r_lo, r_hi = s[f"R_lo_l_{other}"], s[f"R_hi_l_{other}"]
            m_lo, m_hi = s.M_lo, s.M_hi
            carb = 0.0 if pd.isna(s.carbonate) else float(s.carbonate)
            site_info = {
                "soil": s.bod_t,
                "parent_material": s.mat_t,
                "ph_open_land": s.ph_ln,
                "ph_forest": s.ph_wald,
                "moisture": s.moisture,
                "carbonate": {0.0: "none", 0.5: "in places", 1.0: "yes"}.get(
                    carb, "?"
                ),
                "special_site_rating": None
                if pd.isna(s.natveg_n)
                else float(s.natveg_n),
            }
        else:
            r_lo = r_hi = m_lo = m_hi = np.nan
            carb = 0.0
            site_info = None
        site = (carb, (r_lo + r_hi) / 2, m_lo, m_hi)
        fits = [self._soil_fit(c, r_lo, r_hi, m_lo, m_hi) for c, *_ in cands]
        known = [f for f in fits if f is not None]
        neutral = (
            float(np.median(known)) if known else 1.0
        )  # no community: as good as the typical candidate
        scored = [
            (c, nm, w * (neutral if f is None else f), extra)
            for (c, nm, w, extra), f in zip(cands, fits)
        ]
        total = sum(x[2] for x in scored) or 1
        scored.sort(key=lambda x: -x[2])
        types = [
            {
                "code": fmt_code(c) if c else None,
                "name": self.type_name(c) if c else nm,
                "prob": round(sc / total, 3),
            }
            for c, nm, sc, _ in scored[:4]
        ]
        out = {
            "label": label,
            "label_name": self.labels[label][1],
            "municipality": gem_name,
            "ags": ags,
            "site": site_info,
            "types": types,
        }
        if not scored:
            return out
        c, nm, sc, extra = scored[0]
        if c is not None:
            res, level = sd.flora(c, r_lo, r_hi, krs_key)
            entries = crosswalk_entries(c, sd.crosswalk) + extra
        else:
            res, level = {}, "none"
            entries = extra
        flora = [
            {"name": k, "status": v, "de": self._german(k)}
            for k, v in res.items()
        ]
        flora.sort(
            key=lambda f: (f["status"] not in ("fit", "unrated"), f["name"])
        )
        zt = zak_select(entries, site)
        fauna = sd.fauna(zt, ags)
        info = sd.zak_info
        out.update(
            {
                "type": types[0],
                "flora_level": level,
                "flora": flora,
                "n_flora": sum(
                    f["status"] in ("fit", "unrated") for f in flora
                ),
                "habitat_types": [
                    {"code": t, "name": sd.zak_type_names.get(t, "")}
                    for t in zt
                ],
                "fauna": [
                    {
                        "name": f,
                        "de": info.at[f, "DEUTSCHER NAME"],
                        "group": info.at[f, "ARTENGRUPPE"],
                        "status": info.at[f, "STATUS"],
                    }
                    for f in fauna
                ],
            }
        )
        return out

    def type_name(self, c):
        """Returns the name of a biotope type code.

        Args:
            c: Biotope type code.
        """
        names = self.data.type_names
        if c in names:
            return names[c]
        if c % 100 == 0:
            return GROUP_NAMES.get(c // 100, "")
        return names.get(c // 10 * 10, GROUP_NAMES.get(c // 100, ""))

    @functools.lru_cache(maxsize=None)  # noqa: B019 (one instance per process)
    def _german(self, name):
        """Returns the German name of a species, or "".

        Args:
            name: Latin species name.
        """
        sd = self.data
        de = sd.fl[sd.fl.species == name].name_de.dropna()
        return de.iloc[0] if len(de) else ""
