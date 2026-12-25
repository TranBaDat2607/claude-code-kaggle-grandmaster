# Sweeps: many values of one lever (`/kg-grind --sweep`)

Several values of one lever (learning rates, augmentation sets, backbones, loss weights, prompts) are one
experiment: run them as one sweep, not one experiment each, so the full run that wins is judged as the best of all.
`<session>` below is the session id `/kg-grind`'s own commands use.

1. **Screen**: `kgkit screen list`; if none fits, `kgkit screen new s30 --frac 0.3 --folds 0` (whole groups as
   `kgkit folds` used; `--time-col` takes the latest window; `--ids FILE:COL` draws units). The pipeline must
   honour `KG_SCREEN`: the templates do; a custom one follows `/kg-experiment`'s training contract.
2. **Define**: `kgkit sweep new <name> --cmd "<pipeline> --parent {base} --name {sweep}_{variant} {rung_args} {args}"
   --grid --lr=1e-3,3e-4,1e-4 --rung screen=s30,epochs=3 [--rung screen=s60] [--check 2]` (`--variant NAME=ARGS`
   for values that are not a grid; `--base-args` when the baseline's own run needs arguments). Show the user
   `kgkit sweep run <name> --dry-run`: it is what will run.
3. **Run**: `kgkit grind note --session <session> --started <name> --cmd "kgkit sweep run <name>"`, then
   `kgkit sweep run <name> [--parallel N]` (it asks: it runs the command). A stopped sweep resumes with that call.
4. **Decide**: `kgkit sweep decide <name>`, then the finalist's `exp finish` call it prints (several finalists:
   keep only the best). A screen is never kept. The finalists are full runs with OOF and test predictions: run the
   `kgkit blend` call it prints, since a finalist that lost alone can still add to the ensemble. On a fidelity
   WARNING, raise the screen's fidelity before the next sweep relies on it.
