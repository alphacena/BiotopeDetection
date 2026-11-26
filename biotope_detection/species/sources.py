"""Extracts the expected plant and animal species per biotope type.

Sources: the LUBW open land mapping manual (PDF, "Kennzeichnende
Pflanzenarten") and the LUBW FFH habitat type pages (downloaded with
--fetch). Writes biotope_type_names.csv and species_biotope.csv.

Usage:
    python -m biotope_detection.species.sources [--fetch]
"""

import argparse
import csv
import html
import pathlib
import re
import subprocess
import time
import urllib.request

from biotope_detection import paths

INDEX_URL = "https://www.lubw.baden-wuerttemberg.de/natur-und-landschaft/ffh-lebensraumtypen"
MANUAL = str(
    paths.BIOTOPE_DIR
    / "85262-Kartieranleitung_Offenland-Biotopkartierung_Baden-Württemberg.pdf"
)

HEADING = re.compile(
    r"^ {0,10}(\d\d)\.(\d\d) +([A-ZÄÖÜ].*?)(?: \[[\d, -]+\].*)?$"
)
BLOCK_START = re.compile(r"^Kennzeichnende Pflanzenarten *:?(.*)$")
# lines that end a species block (next field of the type description)
BLOCK_END = re.compile(
    r"^(Abgrenzung|Bedingungen|Zuordnung|Pflanzensoziologische|Verbreitungsschwerpunkt|"
    r"Hinweise|Kartierhinweis|Nicht erfasst|Nicht zum|Erfasst werden|Typische "
    r"Tierarten|"
    r"Kennzeichnende Vegetation|Beschreibung|Mindestgröße|Unterschied)"
)
SUBLIST = re.compile(r"In ((?:\d\d\.\d\d(?:,| und| oder)? ?)+)[^:]*:")
NOISE = re.compile(r"© LUBW|Beschreibungen zu den Biotoptypen|^\s*\d+\s*$")
# Latin binomial (optionally subsp./var./agg./s. l.); genus capitalised, epithet
# lower case
SPECIES = re.compile(
    r"\b([A-Z][a-zë]+(?: x)? [a-zë][a-zë-]+(?: (?:subsp|var|ssp)\. "
    r"[a-zë][a-zë-]+)?(?: agg\.| s\. ?l\.| s\. ?str\.)?)"
)
NOT_SPECIES = {
    "In",
    "Kennarten",
    "Arten",
    "Bei",
    "Die",
    "Der",
    "Das",
    "Auf",
    "Zeiger",
    "Vorkommen",
    "Mit",
    "Nur",
    "Sowie",
    "Und",
    "Oder",
    "Am",
    "Im",
    "An",
    "Als",
    "Bestände",
    "Meist",
    "Sonst",
}


def code(a, b):
    """Combines '33', '43' into the biotope code 3343.

    Args:
        a: First two digits.
        b: Last two digits.
    """
    return int(a) * 100 + int(b)


def parse_species(text):
    """Extracts Latin species names from a comma-separated text.

    Args:
        text: Species text.

    Returns:
        List of names.
    """
    text = text.replace("(!)", "")
    out = []
    for m in SPECIES.finditer(text):
        name = re.sub(r"\s+", " ", m.group(1)).strip()
        genus, epithet = name.split(" ")[:2]
        if genus in NOT_SPECIES or epithet in {
            "und",
            "oder",
            "der",
            "die",
            "das",
            "in",
            "sowie",
            "mit",
        }:
            continue
        if not re.match(r"^[A-Z][a-z]+$", genus) or len(genus) < 3:
            continue
        out.append(name.replace("Ranuculus", "Ranunculus"))
    return out


def manual_names(pdf):
    """Reads the biotope type names from the mapping manual headings.

    Args:
        pdf: Mapping manual PDF (needs pdftotext).

    Returns:
        Dict code -> name.
    """
    txt = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    out = {}
    for m in re.finditer(
        r"^ {0,12}(\d\d)\.(\d\d) +([A-ZÄÖÜ][^\[\n]{2,90}?)(?:\s+\[|\s{3,}|$)",
        txt,
        re.M,
    ):
        out.setdefault(code(m.group(1), m.group(2)), m.group(3).strip())
    return out


def ffh_names(ffh_dir):
    """Reads the biotope type names listed on the habitat type pages.

    Args:
        ffh_dir: Folder with the downloaded pages.

    Returns:
        Dict code -> name.
    """
    out = {}
    for f in pathlib.Path(ffh_dir).glob("*.html"):
        for a, b, name in re.findall(
            r"\b(\d\d)\.(\d\d)\)? [–-] ([^\n]+)", section(page_text(f), 1)
        ):
            out.setdefault(code(a, b), name.strip())
    return out


def block_species(main, block):
    """Lists the species of one species block of the mapping manual.

    Args:
        main: Code of the main type the block belongs to, or None.
        block: Lines of the block, or None.

    Returns:
        List of (code, species).
    """
    if block is None or main is None:
        return []
    rows = []
    text = " ".join(block)
    # hyphen at line break (epithets like ruta-muraria)
    text = re.sub(r"-\s+(?=[a-z])", "-", text)
    # split off "In 33.43 und 33.44 zusätzlich ...:" sub-lists
    parts = SUBLIST.split(text)
    # parts: [main text, codes1, text1, codes2, text2, ...] (SUBLIST has one
    # group)
    for sp in parse_species(parts[0]):
        rows.append((main, sp))
    for i in range(1, len(parts) - 1, 2):
        codes = [
            code(*c.split(".")) for c in re.findall(r"\d\d\.\d\d", parts[i])
        ]
        for sp in parse_species(parts[i + 1]):
            rows.extend((c, sp) for c in codes)
    return rows


def manual_species(pdf):
    """Reads the characteristic plants per type from the mapping manual.

    Args:
        pdf: Mapping manual PDF.

    Returns:
        List of (code, species).
    """
    txt = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    rows, main, block = (
        [],
        None,
        None,
    )  # table of contents has headings but no species blocks
    for line in txt:
        if NOISE.search(line):
            continue
        h = HEADING.match(line)
        if h and block is None:
            c = code(h.group(1), h.group(2))
            # Main type XX.X0; subtypes XX.X1.. are defined in its description.
            if c % 10 == 0:
                main = c
            continue
        s = line.strip()
        m = BLOCK_START.match(s)
        if m:
            rows += block_species(main, block)
            block = [m.group(1)]
            continue
        if block is not None:
            if not s and block and block[-1] == "":
                rows += block_species(main, block)
                block = None
                continue
            if BLOCK_END.match(s) or (h is not None):
                rows += block_species(main, block)
                block = None
                if h:
                    c = code(h.group(1), h.group(2))
                    if c % 10 == 0:
                        main = c
                continue
            block.append(s)
    rows += block_species(main, block)
    return rows


def get_text(url):
    """Downloads a page as text.

    Args:
        url: Page URL.

    Returns:
        Page content.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return (
        urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
    )


def fetch_ffh(out_dir):
    """Downloads the index and all habitat type pages of the LUBW website.

    Args:
        out_dir: Target folder.

    Returns:
        List of page URLs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = get_text(INDEX_URL)
    urls = sorted(
        set(
            re.findall(
                r'href="(https://www\.lubw\.baden-wuerttemberg\.de/natur-und-landschaft/\d\d[0-9a-zA-Z]{2}-[^"]+)"',
                idx,
            )
        )
    )
    for u in urls:
        f = out_dir / (u.rsplit("/", 1)[1] + ".html")
        if not f.exists():
            f.write_text(get_text(u), encoding="utf-8")
            time.sleep(0.5)
    return urls


def page_text(path):
    """Converts an HTML page to plain text.

    Args:
        path: HTML file.

    Returns:
        Text.
    """
    t = pathlib.Path(path).read_text(encoding="utf-8", errors="ignore")
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    t = re.sub(r"<(br|p|li|h\d|div|tr|td)[^>]*>", "\n", t)
    t = html.unescape(re.sub(r"<[^>]+>", "", t))
    return re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t\xa0]+", " ", t))


def section(text, number):
    """Returns the text of section 'N. Title' up to section N+1.

    Args:
        text: Page text.
        number: Section number.
    """
    m = re.search(
        rf"\n *{number}\. [A-ZÄÖÜ][^\n]*\n(.*?)(?:\n *{number + 1}\. "
        r"[A-ZÄÖÜ]|\Z)",
        text,
        re.S,
    )
    return m.group(1) if m else ""


def latin_in_parentheses(text):
    """Finds 'German name (Latin name)' mentions.

    Args:
        text: Page text.

    Returns:
        List of (german, latin).
    """
    out = []
    for m in re.finditer(
        r"([A-ZÄÖÜ][\wäöüß-]*(?: [\wäöüß-]+){0,3}) \(([A-Z][a-z]+(?: "
        r"[a-z][a-z-]+)?(?: spp\.| agg\.)?)\)",
        text,
    ):
        latin = m.group(2)
        if " " not in latin and not latin.endswith(
            "spp."
        ):  # genus only, e.g. "(Sphagnum)": keep as genus
            latin = latin + " spp."
        out.append((m.group(1).strip(), latin))
    return out


def ffh_species(ffh_dir):
    """Reads plants and animals from the habitat type pages.

    Args:
        ffh_dir: Folder with the downloaded pages.

    Returns:
        List of (code, species, kingdom, ffh, german).
    """
    rows = []
    for f in sorted(
        pathlib.Path(ffh_dir).glob("[0-9][0-9][0-9a-zA-Z][0-9a-zA-Z]-*.html")
    ):
        ffh = f.name[:4].upper()
        t = page_text(f)
        s1, s2, s3 = section(t, 1), section(t, 2), section(t, 3)
        codes = sorted(
            {code(a, b) for a, b in re.findall(r"\b(\d\d)\.(\d\d)\)? [–-]", s1)}
        )
        plants = latin_in_parentheses(s2)
        plant_names = {la for _, la in plants}
        animals = [
            (de, la)
            for de, la in latin_in_parentheses(s3)
            if la not in plant_names
        ]
        for c in codes:
            rows += [(c, la, "Plantae", ffh, de) for de, la in plants]
            rows += [(c, la, "Animalia?", ffh, de) for de, la in animals]
        if not codes:
            print(f"warning: no biotope types on {f.name}")
    return rows


def main():
    """Extracts the species per biotope type and writes the CSVs."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manual", default=MANUAL)
    p.add_argument("--ffh-dir", default=str(paths.SPECIES_DIR / "ffh_pages"))
    p.add_argument(
        "--fetch",
        action="store_true",
        help="download the habitat type pages first",
    )
    p.add_argument("--out", default=str(paths.SPECIES_DIR))
    a = p.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.fetch:
        print(len(fetch_ffh(pathlib.Path(a.ffh_dir))), "habitat type pages")
    rows = [
        (c, sp, "Plantae", "Kartieranleitung", "", "")
        for c, sp in manual_species(a.manual)
    ]
    rows += [
        (c, sp, k, f"FFH-LRT {ffh}", ffh, de)
        for c, sp, k, ffh, de in ffh_species(a.ffh_dir)
    ]
    rows = sorted(set(rows))
    with open(
        out / "species_biotope.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.writer(fh)
        w.writerow(["code", "species", "kingdom", "source", "ffh", "name_de"])
        w.writerows(rows)
    names = {
        **manual_names(a.manual),
        **ffh_names(a.ffh_dir),
    }  # FFH page names are not wrapped
    with open(
        out / "biotope_type_names.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.writer(fh)
        w.writerow(["code", "name"])
        w.writerows(sorted(names.items()))
    n_types = len({r[0] for r in rows})
    print(
        f"{len(rows)} rows, {n_types} biotope types, "
        f"{len({r[1] for r in rows})} species -> {out / 'species_biotope.csv'}"
    )


if __name__ == "__main__":
    main()
