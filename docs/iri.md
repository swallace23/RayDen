# IRI executable interface

`RayDen.io.iri` ports the stdin/`fort.7` interface from the summer repository's
`modules/run_iri.py`. It requires an existing IRI installation containing an
executable named `iri` and its runtime data. The summer repository does not
contain that executable's Fortran source or a build recipe, so neither is
bundled here. This is the summer driver's input/output protocol, not a generic
interface to every IRI executable.

```python
from RayDen.io.iri import get_iri_alt_table

profile = get_iri_alt_table(
    lat=40., lon=-70., yyyy=2026, mmdd="1012", hour=12.5,
    begin=100., end=600., stepsize=5.,
    iri_dir="~/IRI-zip",
    timeout=120.,
)
altitude_km = profile["h"]
density_m3 = profile["Ne"]
```

Coordinates are geographic degrees, time is UTC, and altitude inputs are km.
The summer driver reports electron density in cm^-3; the helper converts it
to m^-3 and maps negative sentinel densities to zero. It also returns electron,
ion, and neutral temperatures and ion percentages.

If `iri_dir` is omitted, `IRI_TASK_DIR` is used when set, otherwise `~/IRI-zip`.
Each profile call copies the installation into a temporary directory, runs the
executable there, reads its output, and removes the temporary workspace. This
keeps concurrent calls and the original installation's output files separate,
though copying a large installation adds overhead. Executable failures raise
`subprocess.CalledProcessError` with captured stdout/stderr; missing output and
empty tables raise errors rather than returning stale data.

The lower-level `gen_input`, `run_iri`, `read_iri_table`, and FIRIC parsing/input
helpers are available for manual runs. `run_iri` writes directly into its
specified installation directory and is not isolated. `get_iri_te` returns
altitude and electron-plus-ion temperature. `get_iri_Ne_2d` generates a
longitude/altitude density array at a fixed latitude and accepts `iri_dir` and
`timeout` as keyword arguments. These functions do not require Python IRI
bindings or automatically download/build IRI.
