import os
import lzma
import random
import concurrent.futures
from tqdm import tqdm

def handle_single_file(params):
    src_dir, fname, out_path, charset = params
    path = os.path.join(src_dir, fname)
    with lzma.open(path, "rt", encoding="utf-8") as fin:
        contents = fin.read()
    with open(out_path, "a", encoding="utf-8") as fout:
        fout.write(contents)
    return set(contents)

def find_xz_files(path):
    return [f for f in os.listdir(path) if f.endswith(".xz") and os.path.isfile(os.path.join(path, f))]

def process_in_parallel(file_list, base_dir, output_path):
    collected = set()
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [(base_dir, f, output_path, collected) for f in file_list]
        for chars in tqdm(pool.map(handle_single_file, jobs), total=len(file_list)):
            collected |= chars
    return collected

# Directories and file names
data_dir = "openwebtext"
train_out = "train_data.txt"
val_out = "val_data.txt"
vocab_out = "characters.txt"

# Split train/val
all_files = find_xz_files(data_dir)
n_total = len(all_files)
cutoff = int(n_total * 0.9)

train_files = all_files[:cutoff]
val_files = all_files[cutoff:]

# Downsample for manageable size (1%)
sample_fraction = 0.01
train_subset = random.sample(train_files, max(1, int(len(train_files) * sample_fraction)))
val_subset = random.sample(val_files, max(1, int(len(val_files) * sample_fraction)))

# Reset output files
for f in [train_out, val_out]:
    open(f, "w").close()

# Process both sets
train_vocab = process_in_parallel(train_subset, data_dir, train_out)
val_vocab = process_in_parallel(val_subset, data_dir, val_out)

# Merge character sets and write vocab file
full_vocab = train_vocab | val_vocab
with open(vocab_out, "w", encoding="utf-8") as vf:
    for symbol in sorted(full_vocab):
        vf.write(symbol + "\n")
