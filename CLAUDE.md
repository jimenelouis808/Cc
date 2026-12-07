# nanocarbon

Four packages for nanocarbon and nanomaterials research, in one workspace.

| Package | What it does |
|---|---|
| `packages/ramancarbon` | Raman, XRD, XPS and electrochemistry: readers, fitting, analysis, a configurable plot engine, a Tkinter application |
| `packages/carbonforge` | Structures into DFT and MD: Quantum ESPRESSO, SIESTA, LAMMPS, force fields, EDLC cells, reading results back |
| `packages/nanocarbon_lab` | Structure generation: nanotubes, fullerenes, haeckelites, schwarzites, junctions, foams, TMDs, dopants and defects |
| `packages/tbkit` | Parametrisable tight binding: π and sp³ Slater-Koster models, DFTB `.skf`, fitting, self-consistent charges, mean-field Hubbard magnetism, k-points (decision 2 of `docs/PLAN_SUITE.md`) |

## The one rule

**The packages are independent and stay that way.** None imports another. Each
keeps its own `pyproject.toml`, its own version, its own tests and its own
console script, and each must remain installable and lintable on its own.

The workspace exists so they share a lockfile, a licence and CI — not so they
share code. When one package needs another's work it goes through files: structures
as extxyz, and DFT requests as `nanocarbon-dft/1` folders (`docs/INTERCAMBIO_DFT.md`:
tbkit writes them with `dft_exchange`, carbonforge prepares and runs them with
`exchange/`, each with its own reader, writer and tests). Extracting a common core, splitting a package or merging two of
them are separate decisions, none of which has been taken. Until one is, code
does not move between packages.

## Working here

```bash
uv sync --all-packages --extra dev

# Fast suite for one package (~90 s for the largest):
cd packages/nanocarbon_lab
OMP_NUM_THREADS=1 uv run python -m pytest nanocarbon_lab/tests \
    -q -n 4 --dist loadscope -m "not slow"

# Everything, slow tests included:
OMP_NUM_THREADS=1 uv run python -m pytest nanocarbon_lab/tests -q -n 4 --dist loadscope
```

Two things about that command are not optional:

- **`OMP_NUM_THREADS=1`.** The arrays are small, and the linear-algebra
  library's own threading contends with the test workers rather than helping.
  Pinning it cuts the suite from five minutes to ninety seconds.
- **`--dist loadscope`.** The expensive fixtures are class-scoped. Distributing
  by test rebuilds them in every worker.

Tests marked `slow` are mesh-and-relax builds that take minutes each. They run
nightly in CI, not on every push.

## Comments in scripts

Every Python script that runs or sets up a calculation (tbkit recipes, GPAW/QE/SIESTA
inputs, adsorption campaigns, analysis scripts, the ones written to `out/`) carries a
short comment in Spanish above each section saying what it does: the user reads the
scripts to follow the calculation. New scripts are written that way; existing ones get
the comments when they are touched or in dedicated passes. Comments only: such a pass
never changes behaviour.

## Long jobs in cloud sessions (vigilante)

The cloud container is reclaimed when the session has no background task of its own, and
that kills every process started with `nohup`. A background task lasts at most 2 h. After a
container restart, nothing relaunches what died. Every calculation longer than a few minutes
therefore goes through `herramientas/vigilante.sh`, never through a watcher written for the
occasion:

```bash
V=herramientas/vigilante.sh
$V add NAME DIR 'OMP_NUM_THREADS=1 /home/user/Cc/.venv/bin/python script.py ...'  # register
$V check NAME 'test -f result.json'   # optional: "already done" test, skips a relaunch
$V adopt NAME PID                     # optional: take over a process that is already running
$V status
```

Then run `bash herramientas/vigilante.sh watch` with Bash `run_in_background=true` and
`timeout 7200000`.

- **What it does.** Every 60 s it relaunches what is not running. It stops just before 2 h,
  or when everything is done, and prints a summary. The registry is `.vigilante/` (not in
  git; the disk survives restarts). Give `DIR` as an absolute path.
- **When the task ends.** If the output says `rearmar`, run `watch` again the same way. If
  it says `TODO TERMINADO`, report the results.
- **After a restart.** The SessionStart hook (`.claude/hooks/session-start.sh`) relaunches
  dead jobs and asks for the watcher to be re-armed.
- **Safety net.** Keep one `send_later` about every 2 h while jobs remain, in case nothing
  wakes the session.
- **Jobs must be resumable.** A job that exits 0 is done. A failure is retried 3 times. A
  job killed without an exit code (restart, `kill`) is relaunched without counting as a
  failure.
- **One watcher at a time.** A lock makes a second `watch` wait, so re-arming twice is
  harmless.
- **Never `TaskStop` a watcher while jobs run.** Stopping a background task kills everything
  it launched, `setsid` or not. A task ending on its own does not. To stop it, kill the
  watch process by PID.
- **Never edit `vigilante.sh` in place while it runs.** Write a copy and `mv` it over.

## Things that will bite

- **`bpy` pins numpy 1.26.** It is declared as conflicting in the root
  `pyproject.toml` so it cannot dictate the numpy the other packages get. Do
  not remove that declaration: carbonforge's DOS reader needs numpy 2.
- **No `ruff format`.** The code was never formatted with it and 301 of 395
  files would change. Run `ruff check`, not `ruff format`.
- **`carbonforge` and `nanocarbon_lab` overlap.** Both build structures, dope
  them and validate them, from a common ancestor but with no shared git
  history. They have diverged. Reconciling them is a known, deferred piece of
  work — do not do it accidentally while fixing something else.
