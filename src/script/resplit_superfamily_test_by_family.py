"""Re-split the superfamily level of the released data files by family.

`BaseDataset.splitting_dataset` used to make the superfamily-level test set by
putting a random 20% of the rows of each superfamily into test (40% for
ProteinGLUE epitopes). A row is one chain with one region (InterPro) or one
binding site (BioLiP2), so other rows of the same chain, and identical chains of
other PDB entries, landed in train: in the released InterPro and BioLiP2 files,
57-88% of the superfamily_test rows have a sequence that is also in train, and
36-61% of the InterPro and CatBio rows are exact copies of a training row
(same sequence, same labels).

The split now holds out whole families (CATH S35 sequence families) within each
superfamily. This script applies that to the released files without
re-processing them from PDB files:

1. It finds the superfamily-level pool, the rows step 1 of the split kept for
   training: train, superfamily_test and the validation rows taken from
   superfamily_test. Step 1 kept or held out whole (fold_label,
   superfamily_label) pairs, so a validation row whose pair is in train or
   superfamily_test, and not in fold_test, came from superfamily_test; every
   other validation row stays where it is. (In the ProteinGLUE epitope files a
   few heterodimer rows were given new labels after splitting, so 4 fold_test
   rows share a pair with train; the script reports such rows.)
2. It finds each pool row's family: the S35 family of the CATH domain the
   preprocessing matched to the row (the domain of the row's chain with the
   row's fold and superfamily labels; if the chain has several such domains of
   different families, `CATHLabelMappingDataset.retrieve_labels` picks one as
   the preprocessing did).
3. It re-does steps 2 and 3 of `splitting_dataset` on the pool, with the same
   ratios and seed: for each superfamily, hold out a fraction of its families;
   then move a fraction of the held-out rows to validation.

fold_test and the validation rows taken from it are not changed. The rows are
not changed either: the script only moves them between train, validation and
superfamily_test. Splitting the pool from the released files cannot repeat the
exact draw a run from scratch would make (the rows' original order is lost),
so the two give different, equally valid family-level splits.

Usage, from src/ (for the InterPro tasks, after relabel_interpro_with_sifts.py):

    python script/resplit_superfamily_test_by_family.py \
        --data_dir $DIR/struct_token_bench_release_data/data

`--dry_run` prints the effect without writing. Each changed file is kept as
`<file>.random_row_split`, and re-running the script starts again from that
copy. Tokenized caches built from the old files (`<file>_<tokenizer>_tokenized*`)
still hold the old splits: the script lists them, and they must be deleted
before training.
"""

import argparse
import glob
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
from sklearn.model_selection import train_test_split

exc_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # "src/"
sys.path.append(exc_dir)
sys.path.append(os.path.join(exc_dir, "dataset"))

from cath import CATHLabelMappingDataset  # noqa: E402
from splitting import holdout_groups  # noqa: E402

SPLITS = ["train", "validation", "fold_test", "superfamily_test"]
CHANGED_SPLITS = ["train", "validation", "superfamily_test"]
BACKUP_SUFFIX = ".random_row_split"
SEED = 42  # splitting_dataset's default


def interpro_query(row):
    return row["pdb_id"], "None", ""


def biolip2_query(row):
    return row["pdb_id"], str(row["receptor_chain"]), row["receptor_seq"]


def atlas_query(row):
    pdb_id, chain_id = row["pdb_id_chain_id"].split("_")
    return pdb_id, chain_id, "".join(row["annot_df"]["seq"].values)


def epitope_query(row):
    return row["pdb_id"], str(row["chain_id"]), row["annot_seq"]


# task -> (folder under data/, file prefix, (pdb_id, chain_id) of a row,
#          the arguments the dataset passed to retrieve_labels,
#          superfamily_split_ratio, superfamily_valid_ratio), as in the dataset classes
TASKS = {
    "BindInt": ("functional/local/interpro", "processed_structured_binding_label",
                lambda r: (r["pdb_id"], r["chain_id"]), interpro_query, 0.2, 0.2),
    "CatInt": ("functional/local/interpro", "processed_structured_activesite_label",
               lambda r: (r["pdb_id"], r["chain_id"]), interpro_query, 0.2, 0.2),
    "Con": ("functional/local/interpro", "processed_structured_conservedsite_label",
            lambda r: (r["pdb_id"], r["chain_id"]), interpro_query, 0.2, 0.2),
    "Rep": ("functional/local/interpro", "processed_structured_repeat_label",
            lambda r: (r["pdb_id"], r["chain_id"]), interpro_query, 0.2, 0.2),
    "BindBio": ("functional/local/biolip2", "processed_structured_binding_label",
                lambda r: (r["pdb_id"], str(r["receptor_chain"])), biolip2_query, 0.2, 0.2),
    "CatBio": ("functional/local/biolip2", "processed_structured_catalytic_label",
               lambda r: (r["pdb_id"], str(r["receptor_chain"])), biolip2_query, 0.2, 0.2),
    "Flex": ("physicochemical/atlas", "processed_structured",
             lambda r: tuple(r["pdb_id_chain_id"].split("_")), atlas_query, 0.2, 0.2),
    "Ept": ("functional/local/proteinglue_epitoperegion", "processed_structured_epitope_region",
            lambda r: (r["pdb_id"], str(r["chain_id"])), epitope_query, 0.4, 0.4),
}


class FamilyLookup:
    """The S35 family of the CATH domain the preprocessing matched to a row."""

    def __init__(self, cath_dir):
        self.cath = CATHLabelMappingDataset(data_path=cath_dir)
        annot = self.cath.cath_annot
        families = annot.apply(CATHLabelMappingDataset.family_code, axis=1)
        self.domains = defaultdict(list)  # "1oaiA" -> [(fold_label, superfamily_label, family), ...]
        for chain, fold, sf, family in zip(annot["pdb_id_chain_id"], annot["fold_label"],
                                           annot["superfamily_label"], families):
            self.domains[chain].append((fold, sf, family))
        self.counts = Counter()

    def __call__(self, row, chain_key, query):
        pdb_id, chain_id = chain_key(row)
        labels = (row["fold_label"], row["superfamily_label"])
        families = {family for fold, sf, family in self.domains.get(pdb_id + chain_id, [])
                    if (fold, sf) == labels}
        if len(families) == 1:
            self.counts["one domain"] += 1
            return families.pop()
        # several domains of the chain carry the row's labels (or the chain was not given):
        # ask retrieve_labels, which repeats the preprocessing's choice
        res = self.cath.retrieve_labels(*query(row))
        if res is not None and (res[0], res[1]) == labels:
            self.counts["retrieve_labels"] += 1
            return res[3]
        self.counts["unresolved"] += 1
        return None


def sequence(row):
    return row["pdb_chain"].sequence


def pair(row):
    return row["fold_label"], row["superfamily_label"]


def from_superfamily_test(rows):
    """For each validation row: was it taken from the superfamily-level test set?

    Step 1 kept or held out whole (fold_label, superfamily_label) pairs, so a pair seen
    in train or superfamily_test, and not in fold_test, marks a superfamily-level row.
    A pair seen on both sides (possible when labels were re-matched after splitting,
    as for some ProteinGLUE heterodimers) is ambiguous: such a row stays in validation.
    """
    step1_train_pairs = {pair(r) for r in rows["train"] + rows["superfamily_test"]}
    step1_test_pairs = {pair(r) for r in rows["fold_test"]}
    return [pair(r) in step1_train_pairs and pair(r) not in step1_test_pairs for r in rows["validation"]]


def superfamily_pool(rows):
    """The rows step 1 kept for training: train, superfamily_test and their validation rows."""
    flags = from_superfamily_test(rows)
    return rows["train"] + [r for r, f in zip(rows["validation"], flags) if f] + rows["superfamily_test"]


def resplit(rows, families, sf_split_ratio, sf_valid_ratio):
    """Steps 2 and 3 of splitting_dataset on the released files. Returns the new splits."""
    fold_valid = [r for r, f in zip(rows["validation"], from_superfamily_test(rows)) if not f]
    pool = superfamily_pool(rows)
    pool_families = np.array(families, dtype=object)
    superfamily_list = np.array([r["superfamily_label"] for r in pool])

    sf_train_indices, sf_test_indices = [], []
    for sf_idx in sorted(set(superfamily_list.tolist())):
        indices = (superfamily_list == sf_idx).nonzero()[0]
        train_pos, test_pos = holdout_groups(pool_families[indices], sf_split_ratio, SEED)
        sf_train_indices += indices[train_pos].tolist()
        sf_test_indices += indices[test_pos].tolist()
    sf_test_indices, sf_valid_indices = train_test_split(
        sf_test_indices, test_size=sf_valid_ratio, random_state=SEED)

    return {
        "train": [pool[i] for i in sorted(sf_train_indices)],
        "validation": fold_valid + [pool[i] for i in sorted(sf_valid_indices)],
        "fold_test": rows["fold_test"],
        "superfamily_test": [pool[i] for i in sorted(sf_test_indices)],
    }, len(pool)


def overlap(train, test):
    """The number of test rows whose sequence is also in train."""
    seqs = {sequence(r) for r in train}
    return sum(sequence(r) in seqs for r in test)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True,
                        help="the release's data/ folder (holds CATH/, functional/, physicochemical/)")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--dry_run", action="store_true", help="print the effect, write nothing")
    args = parser.parse_args()

    lookup = FamilyLookup(os.path.join(args.data_dir, "CATH"))
    table = []
    for task in args.tasks:
        folder, prefix, chain_key, query, sf_split_ratio, sf_valid_ratio = TASKS[task]
        paths = {split: os.path.join(args.data_dir, folder, f"{prefix}_{split}") for split in SPLITS}
        rows = {}
        for split, path in paths.items():
            source = path + BACKUP_SUFFIX if os.path.exists(path + BACKUP_SUFFIX) else path
            rows[split] = torch.load(source, weights_only=False)
            print(f"{task} {split}: {len(rows[split])} rows from {source}", flush=True)

        pool = superfamily_pool(rows)
        train_pairs = {pair(r) for r in rows["train"] + rows["superfamily_test"]}
        fold_test_shared = sum(pair(r) in train_pairs for r in rows["fold_test"])
        before = dict(lookup.counts)
        families = [lookup(r, chain_key, query) for r in pool]
        # a row without a family is its own group, kept with identical chains
        families = [f if f is not None else f"unresolved:{sequence(r)}" for f, r in zip(families, pool)]
        resolved = {k: lookup.counts[k] - before.get(k, 0) for k in lookup.counts}

        new, pool_size = resplit(rows, families, sf_split_ratio, sf_valid_ratio)
        family_of = {id(r): f for r, f in zip(pool, families)}
        shared_families = len({family_of[id(r)] for r in new["train"]}
                              & {family_of[id(r)] for r in new["superfamily_test"]})
        table.append((task, {s: len(rows[s]) for s in SPLITS}, {s: len(new[s]) for s in SPLITS},
                      overlap(rows["train"], rows["superfamily_test"]),
                      overlap(new["train"], new["superfamily_test"]), shared_families, resolved, pool_size,
                      fold_test_shared))

        if not args.dry_run:
            for split in CHANGED_SPLITS:
                path = paths[split]
                if not os.path.exists(path + BACKUP_SUFFIX):
                    os.rename(path, path + BACKUP_SUFFIX)
                torch.save(new[split], path)
            caches = sorted(c for split in CHANGED_SPLITS for c in glob.glob(paths[split] + "_*tokenized*"))
            if caches:
                print(f"{task}: delete these tokenized caches, they hold the old split:\n  " + "\n  ".join(caches))

    print("\n| Task | train | validation | superfamily_test | sf_test rows with a train sequence | "
          "families in both | family found by |")
    print("|---|---:|---:|---:|---:|---:|---|")
    notes = []
    for task, old, new, old_overlap, new_overlap, shared, resolved, pool_size, fold_test_shared in table:
        if fold_test_shared:
            notes.append(f"{task}: {fold_test_shared} fold_test rows have a (fold, superfamily) pair that "
                         "train or superfamily_test also has (labels re-matched after splitting).")
        cell = lambda s: f"{old[s]} → {new[s]}"  # noqa: E731
        print(f"| {task} | {cell('train')} | {cell('validation')} | {cell('superfamily_test')} | "
              f"{old_overlap} → {new_overlap} | {shared} | "
              + ", ".join(f"{k} {v}" for k, v in sorted(resolved.items())) + " |")
    print("\nfold_test is unchanged." + (" Dry run: nothing written." if args.dry_run else ""))
    for note in notes:
        print("Note: " + note)


if __name__ == "__main__":
    main()
