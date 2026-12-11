# Running rf_ehull on Longleaf

Replace `ONYEN` with your login. Run the `scp` lines from your own computer, in the folder where you saved the files.

## 1. Download the files from the project folder
From `/mnt/project-files/rf_ehull/`, download:
- `rf_ehull.py`
- `longleaf/rf_ehull.slurm`
- `longleaf/data_check.py`
- `max_465_train.csv`, `max_40_test.csv`, `max_2020_predict.csv` (from `/mnt/project-files/`)

## 2. Copy them to Longleaf
```bash
ssh ONYEN@longleaf.unc.edu "mkdir -p ~/rf_ehull/data"
scp rf_ehull.py rf_ehull.slurm data_check.py ONYEN@longleaf.unc.edu:~/rf_ehull/
scp max_465_train.csv max_40_test.csv max_2020_predict.csv ONYEN@longleaf.unc.edu:~/rf_ehull/data/
```

## 3. Log in and check the data (no installs needed)
```bash
ssh ONYEN@longleaf.unc.edu
cd ~/rf_ehull
python3 data_check.py ~/rf_ehull/data
```
Check that the row counts are 465 / 40 / 2020, there are 50 descriptors, the overlap counts are 0, and the E_hull ranges look sensible.

## 4. Find the Python module and partition, then edit the job
```bash
module avail python          # pick a python/3.x name and put it in rf_ehull.slurm
sacctmgr show assoc user=$USER format=account,partition   # your account and partitions
nano rf_ehull.slurm          # set --account, --partition, and the module line
```

## 5. Submit
```bash
sbatch rf_ehull.slurm
squeue -u $USER              # job status
tail -f rf_ehull_<JOBID>.out # live log (Ctrl+C stops tail, not the job)
```
The first run builds the virtual environment in `~/rf_ehull/venv` and takes a few minutes. Later runs reuse it.

## 6. Get the results
When the job finishes, the output is in `~/rf_ehull/results_<JOBID>/`: `rf_results.json`, `rf_test_predictions.csv`, `rf_predict_2020.csv`, the feature importances, and the three plots.
```bash
# from your computer:
scp -r ONYEN@longleaf.unc.edu:~/rf_ehull/results_<JOBID> .
```

## Troubleshooting
- `Invalid account` or `Invalid partition`: fix the `#SBATCH` lines using the `sacctmgr` output from step 4.
- `ModuleNotFoundError`: delete `~/rf_ehull/venv` and submit again so the environment rebuilds.
- Job out of memory: the search needs under 4 GB, so 16 GB is generous. If it still fails, raise `--mem`.
