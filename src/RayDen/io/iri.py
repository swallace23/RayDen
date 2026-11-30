"""IRI executable interface ported from haystack_26X/modules/run_iri.py.

The external executable and its runtime data must be installed separately.
"""
import os
import re
import shutil
import subprocess as sp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _iri_directory(directory):
    return Path(directory if directory is not None else
                os.environ.get("IRI_TASK_DIR", Path.home() / "IRI-zip")).expanduser().resolve()


def gen_input(lat: float,lon: float, yyyy: int, mmdd: str, hour: int,
              height: float, var: int, begin: float, end: float, 
              stepsize: float, FIRI=False,FIRIC=False,tec=False,tec_lower=0,
              tec_upper=0, options=0, iut=1,jmag=0, fname="input.txt"):
    """
    Generate input file for IRI run.

    Parameters
    ----------
    lat : float
        deg
    lon : float
        deg
    yyyy : float
    mmdd : str
    hour : float
    height : float
        km
    var : int
        1/2/../8 for height/lat/long/year/month/day/day of year/hour
    begin : float
        Start value for var
    end : float
        end value for var
    stepsize : float
        stepsize for var
    iut : int
        0 for time in LT, 1 for time in UT
    options : int
        0 for standard, 1 for custom (1 not supported atm)
    jmag : int
        0 for geographic, 1 for geomagnetic lat/lon
    """
    l1 = f"{jmag},{lat},{lon}"
    l2 = f"{yyyy},{mmdd},{iut},{hour}"
    l3 = f"{height}"
    l4 = f"{var}"
    l5 = f"{begin},{end},{stepsize}"
    if FIRI: 
        l6 = "4"
    elif FIRIC:
        l4 = "8"
        l6 = "2"
        l5 = "0,23,1"
    else:
        l6="0"
    if not tec:
        l7 = "0,0"
    else:
        l7 = f"{tec_lower},{tec_upper}"
    l8 = f"{options}"
    l9 = "0"
    lines = [l1,l2,l3,l4,l5,l6,l7,l8,l9]
    with open(fname,"w") as f:
        f.write("\n".join(lines)+"\n")

def gen_input_firic(lat,lon,yyyy,mmdd,hour,fname="input.txt"):
    l1=f"0,{lat},{lon}"
    l2 = f"{yyyy},{mmdd},{1},{hour}"
    l3 = "0"
    l4 = "8"
    l5 = "0,23,1"
    l6="2"
    l7="0,0"
    l8="0"
    l9="0"
    lines = [l1,l2,l3,l4,l5,l6,l7,l8,l9]
    with open(fname,"w") as f:
        f.write("\n".join(lines)+"\n")

def run_iri(iri_dir=None, *, input_file="input.txt", timeout=None):
    """Run the installed IRI executable using its directory for data files.

    iri_dir defaults to IRI_TASK_DIR or ~/IRI-zip. The executable must be
    named ``iri`` and accept the summer driver's stdin format. Returns the
    output Path. This low-level function writes fort.7 in iri_dir; use
    get_iri_alt_table for isolated calls. Failures retain captured stderr.
    """
    directory = _iri_directory(iri_dir)
    executable = directory / "iri"
    if not executable.is_file():
        raise FileNotFoundError(f"IRI executable not found: {executable}")
    input_path = Path(input_file)
    if not input_path.is_absolute():
        input_path = directory / input_path
    output_path = directory / "fort.7"
    output_path.unlink(missing_ok=True)
    with input_path.open() as stream:
        sp.run([str(executable)], stdin=stream, cwd=directory,
               capture_output=True, text=True, check=True, timeout=timeout)
    if not output_path.is_file():
        raise FileNotFoundError(f"IRI completed but did not produce {output_path}")
    return output_path

EXPECTED_NCOLS = 15

def parse_iri_row(line):
    parts = line.split()

    # first 6 columns are safe: h, Ne, Ne/NmF2, Tn, Ti, Te
    first = parts[:6]
    rest = parts[6:]

    # repair glued ion columns if needed
    while len(first) + len(rest) < EXPECTED_NCOLS:
        for i, tok in enumerate(rest):
            # common glued case like "01000" = "0", "1000"
            if tok.isdigit() and len(tok) > 3:
                rest = rest[:i] + [tok[:-3], tok[-3:]] + rest[i+1:]
                break
        else:
            raise ValueError(f"Could not repair row: {line}")

    if len(first) + len(rest) != EXPECTED_NCOLS:
        raise ValueError(f"Expected {EXPECTED_NCOLS} columns: {line}")
    return [float(x.replace("D", "E").replace("d", "e")) for x in first + rest]
def read_iri_table(fname="fort.7"):
    rows = []
    NmF2 = hmF2 = NmE = np.nan

    with open(fname) as f:
        for line in f:
            parts = line.split()
            if "Peak Densities" in line:
                m = re.search(r"NmF2=\s*([0-9.]+)", line)
                if m:
                    NmF2 = float(m.group(1))
                m = re.search(r"NmE=\s*([0-9.]+)", line)
                if m:
                    NmE = float(m.group(1))
            elif "Peak Heights" in line:
                m = re.search(r"hmF2=\s*([0-9.]+)", line)
                if m:
                    hmF2 = float(m.group(1))
            if not parts:
                continue

            try:
                float(parts[0])
            except ValueError:
                continue

            rows.append(parse_iri_row(line))

    if not rows:
        raise ValueError(f"No IRI table rows found in {fname}")
    return {
        'table': np.array(rows),
        'NmF2': NmF2,
        'hmF2': hmF2,
        'NmE': NmE
    }
def read_iri_table_firic(fname="fort.7"):
    rows = []
    with open(fname) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            try:
                float(parts[0])
            except ValueError:
                continue
            if len(parts) >=10:
                rows.append([float(x) for x in parts[:10]])
    if not rows:
        raise ValueError(f"No FIRIC table rows found in {fname}")
    arr = np.array(rows)
    return {
        "table": arr,
        "hour": arr[:, 0],
        "M3000": arr[:, 1],
        "B0": arr[:, 2],
        "B1": arr[:, 3],
        "valley_width": arr[:, 4],
        "valley_depth": arr[:, 5],
        "foF2": arr[:, 6],
        "foF1": arr[:, 7],
        "foE": arr[:, 8],
        "foD": arr[:, 9],
    }
def get_iri_alt_table(lat, lon, yyyy, mmdd, hour, begin, end, stepsize,
                      *, iri_dir=None, timeout=None):
    """Generate an IRI altitude profile through an installed executable.

    Parameters
    ----------
    lat, lon : float
        Geographic latitude and longitude in degrees.
    yyyy : int
        Calendar year.
    mmdd : str or int
        Month/day in MMDD format.
    hour : float
        UTC hour, including fractional hours.
    begin, end, stepsize : float
        Inclusive altitude range and positive spacing in km.
    iri_dir : path-like, optional
        Installation directory containing ``iri`` and its runtime data.
        Defaults to IRI_TASK_DIR, then ~/IRI-zip. No Python IRI bindings
        are required. The installation is copied to a temporary workspace
        for each invocation to isolate Fortran output files.
    timeout : float, optional
        Maximum executable runtime in seconds.

    Returns
    -------
    profile : dict
        Arrays h (km), Ne (m^-3), NePeak, Tn/Ti/Te (K), and ion
        percentages O%, N%, H%, O2%, NO%. The summer driver's table
        reports Ne in cm^-3, converted here to m^-3; negative sentinels
        are replaced with zero. Requires that driver's 15-column format.
    """
    if not np.all(np.isfinite([lat, lon, hour, begin, end, stepsize])) or stepsize <= 0 or end < begin:
        raise ValueError("Coordinates/range must be finite, end >= begin, stepsize > 0")
    directory = _iri_directory(iri_dir)
    if not (directory / "iri").is_file():
        raise FileNotFoundError(f"IRI executable not found: {directory / 'iri'}")
    with TemporaryDirectory(prefix="rayden-iri-") as temporary:
        workspace = Path(temporary) / "installation"
        shutil.copytree(directory, workspace)
        gen_input(lat, lon, yyyy, mmdd, hour, 200, 1, begin, end, stepsize,
                  fname=workspace / "input.txt")
        data = read_iri_table(run_iri(workspace, timeout=timeout))["table"]
    return {
        "h": data[:, 0], "Ne": np.maximum(data[:, 1], 0.) * 1e6,
        "NePeak": data[:, 2], "Tn": data[:, 3], "Ti": data[:, 4],
        "Te": data[:, 5], "O%": data[:, 6] / 10,
        "N%": data[:, 7] / 10, "H%": data[:, 8] / 10,
        "O2%": data[:, 9] / 10, "NO%": data[:, 10] / 10,
    }


def get_iri_te(lat, lon, yyyy, mmdd, hour, begin, end, stepsize, **kwargs):
    """Return altitude (km) and electron-plus-ion temperature (K)."""
    data = get_iri_alt_table(lat, lon, yyyy, mmdd, hour, begin, end, stepsize, **kwargs)
    return data["h"], data["Te"] + data["Ti"]


def get_iri_Ne_2d(lat:float,lon_range:tuple,alt_range:tuple,yyyy,mmdd,
                          hour,lon_step,alt_step, **kwargs):
    lons = np.arange(lon_range[0],lon_range[1],lon_step)
    alts = np.arange(alt_range[0],alt_range[1]+alt_step,alt_step)
    Ne = np.zeros((len(lons),len(alts)))
    for i,lon in enumerate(lons):
        ir = get_iri_alt_table(lat,lon,yyyy,mmdd,hour, alt_range[0],alt_range[1],alt_step, **kwargs)
        Ne[i,:]=ir["Ne"]
    res = {
        'h': alts,
        'lon': lons,
        'Ne': Ne
    }
    return res
