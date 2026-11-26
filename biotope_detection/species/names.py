"""Resolves species names and attaches indicator values and GBIF records.

Names are matched against the GBIF backbone, EIVE indicator values
(moisture, reaction, ...) are attached and GBIF records are counted per
district of Baden-Württemberg. All web requests are cached in
gbif_cache.json. Writes species.csv and species_districts.csv.

Usage:
    python -m biotope_detection.species.names
"""

import argparse
import concurrent.futures
import json
import pathlib
import re
import threading
import time
import urllib.parse
import urllib.request

import pandas as pd

from biotope_detection import paths

API = "https://api.gbif.org/v1"
BW = "DEU.1_1"  # GADM id of Baden-Württemberg
# EIVE (Euro+Med) names for common German-flora synonyms the GBIF backbone does
# not resolve to
SYNONYMS = {
    "Bromus erectus": "Bromopsis erecta",
    "Bromus sterilis": "Anisantha sterilis",
    "Bromus tectorum": "Anisantha tectorum",
    "Deschampsia flexuosa": "Avenella flexuosa",
    "Lotus uliginosus": "Lotus pedunculatus",
    "Lychnis flos-cuculi": "Silene flos-cuculi",
    "Lychnis viscaria": "Viscaria vulgaris",
    "Persicaria bistorta": "Bistorta officinalis",
    "Polygonum bistorta": "Bistorta officinalis",
    "Hieracium pilosella": "Pilosella officinarum",
    "Hieracium lactucella": "Pilosella lactucella",
    "Festuca pratensis": "Lolium pratense",
    "Festuca gigantea": "Lolium giganteum",
    "Helictotrichon pubescens": "Avenula pubescens",
    "Helictotrichon pratensis": "Helictochloa pratensis",
    "Ranunculus ficaria": "Ficaria verna",
    "Potentilla anserina": "Argentina anserina",
    "Potentilla palustris": "Comarum palustre",
    "Elymus repens": "Elytrigia repens",
    "Mycelis muralis": "Lactuca muralis",
    "Conyza canadensis": "Erigeron canadensis",
    "Silene alba": "Silene latifolia",
    "Cardaminopsis arenosa": "Arabidopsis arenosa",
    "Aster linosyris": "Galatella linosyris",
    "Phalaris arundinacea": "Phalaroides arundinacea",
    "Sesleria albicans": "Sesleria caerulea",
    "Trichophorum caespitosum": "Trichophorum cespitosum",
    "Stellaria aquatica": "Myosoton aquaticum",
    "Sedum telephium": "Hylotelephium telephium",
    "Orchis ustulata": "Neotinea ustulata",
    "Potamogeton pectinatus": "Stuckenia pectinata",
    "Lotus corniculatus": "Lotus corniculatus",
    "Leontodon hispidus subsp. hyoseroides": "Leontodon hispidus",
    "Myosotis palustris agg.": "Myosotis scorpioides",
    "Eleocharis palustris agg.": "Eleocharis palustris",
    "Ranunculus aquatilis agg.": "Ranunculus aquatilis",
    "Cerastium holosteoides subsp. vulgare": "Cerastium fontanum",
    "Centaurea nigra subsp. nemoralis": "Centaurea nigra",
    "Valeriana officinalis s.l.": "Valeriana officinalis",
    "Chenopodium bonus-henricus": "Blitum bonus-henricus",
    "Chenopodium glaucum": "Oxybasis glauca",
    "Chenopodium rubrum": "Oxybasis rubra",
    "Chenopodium hybridum": "Chenopodiastrum hybridum",
    "Chenopodium botrys": "Dysphania botrys",
    "Gentiana ciliata": "Gentianopsis ciliata",
    "Gentiana germanica": "Gentianella germanica",
    "Thlaspi caerulescens": "Noccaea caerulescens",
    "Tragopogon orientalis": "Tragopogon pratensis",
    "Atriplex hastata": "Atriplex prostrata",
    "Apium nodiflorum": "Helosciadium nodiflorum",
    "Salix fragilis": "Salix euxina",
    "Alnus alnobetula": "Alnus alnobetula",
}
EIVE_COLS = {
    "EIVEres-M": "M",
    "EIVEres-M.nw3": "M_nw",
    "EIVEres-R": "R",
    "EIVEres-R.nw3": "R_nw",
    "EIVEres-N": "N",
    "EIVEres-L": "L",
    "EIVEres-T": "T",
}
_lock = threading.Lock()


class Cache:
    """JSON cache of GBIF API responses with retry on rate limits."""

    def __init__(self, path):
        """Loads the cache.

        Args:
            path: JSON cache file.
        """
        self.path = pathlib.Path(path)
        self.data = (
            json.loads(self.path.read_text()) if self.path.exists() else {}
        )
        self.n_new = 0

    def get(self, url):
        """Returns the JSON response of a URL, cached.

        Args:
            url: API URL.

        Returns:
            Parsed JSON.
        """
        with _lock:
            if url in self.data:
                return self.data[url]
        for attempt in range(7):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "BiotopeDetection species lookup"},
                )
                res = json.loads(urllib.request.urlopen(req, timeout=60).read())
                break
            except (
                Exception
            ):  # rate limit (HTTP 429) or network: back off up to ~2 min
                if attempt == 6:
                    self.save()
                    raise
                time.sleep(min(120, 2**attempt * 3))
        with _lock:
            self.data[url] = res
            self.n_new += 1
            if self.n_new % 200 == 0:
                self.save()
        return res

    def save(self):
        """Writes the cache atomically."""
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        tmp.replace(self.path)


def clean(name):
    """Strips agg./s.l./spp. suffixes from a name for GBIF.

    Args:
        name: Species name.

    Returns:
        Cleaned name.
    """
    return re.sub(
        r" (agg\.|s\. ?l\.|s\. ?str\.|spp\.|div|spec)$", "", name
    ).strip()


def match(cache, name, kingdom):
    """Matches a name against the GBIF backbone.

    Args:
        cache: Cache.
        name: Species name.
        kingdom: Kingdom used to resolve ambiguous names.

    Returns:
        GBIF match result.
    """
    q = urllib.parse.urlencode({"name": clean(name), "verbose": "false"})
    r = cache.get(f"{API}/species/match?{q}")
    if r.get("matchType") in ("NONE", "HIGHERRANK"):
        q = urllib.parse.urlencode(
            {"name": clean(name), "verbose": "false", "kingdom": kingdom}
        )
        r2 = cache.get(f"{API}/species/match?{q}")
        if r2.get("matchType") in ("EXACT", "FUZZY"):
            return r2
    return r


def districts(cache, key):
    """Counts GBIF records of a taxon per district of Baden-Württemberg.

    Args:
        cache: Cache.
        key: GBIF taxon key.

    Returns:
        GBIF facet search result.
    """
    q = urllib.parse.urlencode(
        {
            "gadmGid": BW,
            "taxonKey": key,
            "limit": 0,
            "facet": "gadmLevel2Gid",
            "facetLimit": 100,
        }
    )
    return cache.get(f"{API}/occurrence/search?{q}")


def eive_name(row, eive_taxa):
    """Finds the EIVE taxon of a species row.

    Args:
        row: Species row with name and accepted name.
        eive_taxa: Index of EIVE taxon names.

    Returns:
        EIVE taxon name, or None.
    """
    for cand in (
        row["name"],
        clean(row["name"]),
        SYNONYMS.get(row["name"]),
        row["accepted"],
        " ".join(str(row["accepted"]).split()[:2]),
    ):
        if cand and cand in eive_taxa:
            return cand
    return None


def main():
    """Resolves all names and writes species.csv and species_districts.csv."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", default=str(paths.SPECIES_DIR))
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    d = pathlib.Path(a.dir)
    cache = Cache(d / "gbif_cache.json")

    flora = pd.read_csv(d / "species_biotope.csv")
    zak = pd.read_excel(
        d / "zak" / "ZAK_Arten_Habitatstrukturtypen.xlsx",
        sheet_name="HABITATZUORDNUNG",
    )
    names = pd.DataFrame(
        {
            "name": sorted(
                set(flora.species)
                | set(zak["WISSENSCHAFTLICHER NAME"].str.strip())
            )
        }
    )
    names["source"] = [
        "zak"
        if n in set(zak["WISSENSCHAFTLICHER NAME"].str.strip())
        else "flora"
        for n in names.name
    ]

    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        m = list(
            ex.map(
                lambda n, s: match(
                    cache, n, "Animalia" if s == "zak" else "Plantae"
                ),
                names.name,
                names.source,
            )
        )
    names["rank"] = [r.get("rank") for r in m]
    names["match"] = [r.get("matchType") for r in m]
    names["gbif_key"] = [
        r.get("acceptedUsageKey") or r.get("usageKey") for r in m
    ]
    names["accepted"] = [r.get("species") or r.get("canonicalName") for r in m]
    for k in ["kingdom", "phylum", "class", "order", "family"]:
        names[k] = [r.get(k) for r in m]
    # parser noise ("Reihe von") and syntaxa ("Salicetum elaeagni") get no
    # species/genus match
    names["keep"] = (
        (
            names["match"].isin(["EXACT", "FUZZY"])
            & names["rank"].isin(["SPECIES", "SUBSPECIES", "VARIETY", "GENUS"])
        )
        | (names.source == "zak")
    ).astype(int)

    e = pd.read_csv(d / "eive" / "eive.csv")
    e = e[
        e.TaxonRank.isin(["Species", "Aggregate", "Genus", "Subspecies"])
    ].drop_duplicates("TaxonConcept")
    e = e.set_index("TaxonConcept")
    names["eive_name"] = names.apply(eive_name, axis=1, args=(e.index,))
    for src, dst in EIVE_COLS.items():
        names[dst] = names.eive_name.map(e[src])
    # GBIF homonym problems (Sorbus aria -> family, Festuca pratensis -> none):
    # EIVE knows the name
    rescue = (
        (names.keep == 0) & names.eive_name.notna() & (names.source == "flora")
    )
    names.loc[rescue, ["keep", "kingdom"]] = [1, "Plantae"]
    plants = (names.keep == 1) & (names.kingdom == "Plantae")
    print(
        f"{plants.sum()} plant names, {names[plants].eive_name.notna().sum()} "
        "with EIVE values"
    )

    keys = sorted({int(k) for k in names.gbif_key[names.keep == 1].dropna()})
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        res = dict(zip(keys, ex.map(lambda k: districts(cache, k), keys)))
    cache.save()
    rows = [
        (k, c["name"], c["count"])
        for k, r in res.items()
        for f in r.get("facets", [])
        for c in f["counts"]
    ]
    pd.DataFrame(rows, columns=["gbif_key", "gid", "n"]).to_csv(
        d / "species_districts.csv", index=False
    )
    names["n_bw"] = names.gbif_key.map(
        {k: r.get("count", 0) for k, r in res.items()}
    )
    names.to_csv(d / "species.csv", index=False)
    print(
        f"{len(names)} names, {names.keep.sum()} kept, {len(rows)} "
        "species-district rows, "
        f"{cache.n_new} new web requests -> {d / 'species.csv'}"
    )


if __name__ == "__main__":
    main()
