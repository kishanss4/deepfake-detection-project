# Training on Kaggle

For a computer without a suitable GPU. The data contains faces of real people and comes under research licences: keep the
data set and the notebook **private**.

1. `python ml/cloud/pack.py` collects everything in `data/kaggle/dataset` (13 GB, mostly hard links).
2. On kaggle.com: Create, New Dataset, upload all files of that folder, name it `underlight-data`, leave it private.
3. Create, New Notebook, File, Import Notebook: `ml/cloud/underlight.ipynb`. Follow the three points at its top.
4. Save Version, Save & Run All.
5. When it has finished, download the output and put its `runs` folder into this repository.

After a change of code only: `pack.py --code-only`, then upload `code.pack` as a new version of the data set.

## Voice expert

`ml/cloud/voice.ipynb` needs no data set: it fetches this public repository and the public speech data by itself. Import it,
set the accelerator to GPU T4 x2 and the internet to on, then Save & Run All.
