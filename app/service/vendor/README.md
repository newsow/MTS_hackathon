Inference code vendored from this repository to keep `app/` a standalone Docker context.

- `assemble.py`, `dates.py`: `src/rules/`, commit `e7cc5b7`; import path adapted; assemble.py also includes the verified empty-object-name fix from local 1be5871.
- `salvage.py`: `fast/salvage.py`, same commit.
- `prompt.py`: literal `MODEL`, `REVISION`, `SYSTEM` from `training/data.py`, same commit.
- `lines.py`: `MTS_hachathon_lines/fast/lines.py`, commit `bfbf5ca` (available in another branch).
- `../catalog.json`: exact copy of `docs/data/catalog.json`.

No training modules, gold labels, or corpus files are included in the Docker image.
`far` intentionally preserves the training convention of 235 days before the call;
it is an approximation from the existing training pipeline, not an observed date.
