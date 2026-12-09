"""Re-split the released data files by protein, as the paper describes the split.

The paper (App. A.2) puts "80% of the proteins in each superfamily" in training
and the rest in the superfamily-level test set, and takes 20% of the test data
for validation. `BaseDataset.splitting_dataset` did both by rows. A row is one
chain with one region (InterPro) or one binding site (BioLiP2), and the same
protein can be several chains, so rows of one protein landed in train and in
superfamily_test (57-88% of the InterPro and BioLiP2 superfamily_test rows have
a sequence that is also in train), and in validation and the test sets.

The split now moves whole proteins: rows that share a UniProt accession or a
sequence (dataset/splitting.py). This script applies that to the released files
without re-processing them from PDB files:

1. Pools. Step 1 of the split held out whole (fold_label, superfamily_label)
   pairs. The fold-level pool is fold_test and the validation rows whose pair
   is not in train or superfamily_test; the rest (train, superfamily_test and
   their validation rows) is the superfamily-level pool. (In the ProteinGLUE
   epitope files a few heterodimer rows were given new labels after splitting,
   so a pair can be on both sides; such validation rows count as fold-level.)
2. A protein in both pools (a multi-domain protein whose entries match domains
   of different superfamilies) keeps the pool with more of its rows (ties: the
   superfamily-level pool), and its other rows are dropped.
3. In the superfamily-level pool, each superfamily's proteins are split by the
   task's superfamily_split_ratio: held-out proteins form superfamily_test.
4. Validation takes fold_valid_ratio of fold_test's proteins and
   superfamily_valid_ratio of superfamily_test's proteins.

Ratios and seed are those of the dataset classes. The rows themselves are not
changed. Splitting from the released files cannot repeat the draw a run from
scratch would make (the rows' original order is lost), so the two give
different, equally valid protein-level splits.

Usage, from src/ (for the InterPro tasks, after relabel_interpro_with_sifts.py):

    python script/resplit_by_protein.py --data_dir $DIR/struct_token_bench_release_data/data

With `--full_cath_codes` the script redoes the whole split instead, fold level included
(`splitting.split_rows`): each row's fold and superfamily become the full codes of its CATH
domain ("1.10.8", "1.10.8.10") rather than the release's per-level numbers, which name many
unrelated nodes (topology 8 is 1.10.8, 2.170.8 and 4.10.8). This changes fold_test too.

`--dry_run` prints the effect without writing. Each original file is kept as
`<file>.random_row_split`, and re-running the script starts again from that
copy. Tokenized caches built from the old files (`<file>_<tokenizer>_tokenized*`)
still hold the old splits: the script lists them, and they must be deleted
before training.
"""

import argparse
import glob
import itertools
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

exc_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # "src/"
sys.path.append(exc_dir)
sys.path.append(os.path.join(exc_dir, "dataset"))

from cath import CATHLabelMappingDataset  # noqa: E402
from splitting import drop_straddling, holdout_groups, holdout_proteins, protein_groups, protein_keys, split_rows  # noqa: E402

SPLITS = ["train", "validation", "fold_test", "superfamily_test"]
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


def chain_of(row):
    return row["pdb_id"], str(row["chain_id"])


# task -> (folder under data/, file prefix, (pdb_id, chain_id) of a row, the arguments the dataset passed
#          to retrieve_labels, fold_split_ratio, fold_valid_ratio, superfamily_split_ratio,
#          superfamily_valid_ratio), as in the dataset classes
TASKS = {
    "BindInt": ("functional/local/interpro", "processed_structured_binding_label", chain_of, interpro_query, .4, .2, .2, .2),
    "CatInt": ("functional/local/interpro", "processed_structured_activesite_label", chain_of, interpro_query, .4, .2, .2, .2),
    "Con": ("functional/local/interpro", "processed_structured_conservedsite_label", chain_of, interpro_query, .4, .2, .2, .2),
    "Rep": ("functional/local/interpro", "processed_structured_repeat_label", chain_of, interpro_query, .4, .2, .2, .2),
    "BindBio": ("functional/local/biolip2", "processed_structured_binding_label",
                lambda r: (r["pdb_id"], str(r["receptor_chain"])), biolip2_query, .4, .2, .2, .2),
    "CatBio": ("functional/local/biolip2", "processed_structured_catalytic_label",
               lambda r: (r["pdb_id"], str(r["receptor_chain"])), biolip2_query, .4, .2, .2, .2),
    "Flex": ("physicochemical/atlas", "processed_structured",
             lambda r: tuple(r["pdb_id_chain_id"].split("_")), atlas_query, .4, .2, .2, .2),
    "Ept": ("functional/local/proteinglue_epitoperegion", "processed_structured_epitope_region",
            chain_of, epitope_query, .5, .2, .4, .4),
}


class FamilyLookup:
    """The S35 family of the CATH domain the preprocessing matched to a row (for reports and exports)."""

    def __init__(self, cath_dir):
        self.cath = CATHLabelMappingDataset(data_path=cath_dir)
        annot = self.cath.cath_annot
        families = annot.apply(CATHLabelMappingDataset.family_code, axis=1)
        self.domains = defaultdict(list)  # "1oaiA" -> [(fold_label, superfamily_label, family), ...]
        for chain, fold, sf, family in zip(annot["pdb_id_chain_id"], annot["fold_label"],
                                           annot["superfamily_label"], families):
            self.domains[chain].append((fold, sf, family))
        self.counts = Counter()

    @staticmethod
    def matches(family, row):
        """Does a family code fall under the row's fold and superfamily labels?

        The released files hold CATH's per-level numbers (8, 10); files split with
        full codes hold "1.10.8" and "1.10.8.10".
        """
        fold, sf, parts = row["fold_label"], row["superfamily_label"], family.split(".")
        if isinstance(fold, str) and "." in fold:
            return ".".join(parts[:3]) == fold and ".".join(parts[:4]) == sf
        return (int(parts[2]), int(parts[3])) == (int(fold), int(sf))

    def __call__(self, row, chain_key, query):
        pdb_id, chain_id = chain_key(row)
        families = {family for _, _, family in self.domains.get(pdb_id + chain_id, [])
                    if self.matches(family, row)}
        if len(families) == 1:
            self.counts["one domain"] += 1
            return families.pop()
        # several domains of the chain carry the row's labels (or the chain was not given):
        # ask retrieve_labels, which repeats the preprocessing's choice
        res = self.cath.retrieve_labels(*query(row), return_family=True)
        if res is not None and self.matches(res[3], row):
            self.counts["retrieve_labels"] += 1
            return res[3]
        self.counts["unresolved"] += 1
        return None


def pair(row):
    return row["fold_label"], row["superfamily_label"]


def resplit(rows, ratios):
    """Steps 1-4 of the docstring. Returns the new splits and the number of dropped rows."""
    fold_valid_ratio, sf_split_ratio, sf_valid_ratio = ratios
    sf_pairs = {pair(r) for r in rows["train"] + rows["superfamily_test"]}
    fold_pairs = {pair(r) for r in rows["fold_test"]}
    sf_level_valid = [pair(r) in sf_pairs and pair(r) not in fold_pairs for r in rows["validation"]]
    sf_pool = rows["train"] + [r for r, f in zip(rows["validation"], sf_level_valid) if f] + rows["superfamily_test"]
    fold_pool = rows["fold_test"] + [r for r, f in zip(rows["validation"], sf_level_valid) if not f]

    everything = sf_pool + fold_pool
    proteins = protein_groups([protein_keys(r) for r in everything])
    sf_idx, fold_idx, dropped = drop_straddling(np.arange(len(sf_pool)),
                                                len(sf_pool) + np.arange(len(fold_pool)), proteins)

    superfamilies = np.array([everything[i]["superfamily_label"] for i in sf_idx])
    train_pos, test_pos = holdout_proteins(superfamilies, proteins[sf_idx], sf_split_ratio, SEED)
    sf_train, sf_test = sf_idx[train_pos], sf_idx[test_pos]

    keep, valid = holdout_groups(proteins[fold_idx], fold_valid_ratio, SEED)
    fold_test, fold_valid = fold_idx[keep], fold_idx[valid]
    keep, valid = holdout_groups(proteins[sf_test], sf_valid_ratio, SEED)
    sf_test, sf_valid = sf_test[keep], sf_test[valid]

    take = lambda idx: [everything[i] for i in sorted(idx.tolist())]  # noqa: E731
    new = {"train": take(sf_train), "validation": take(fold_valid) + take(sf_valid),
           "fold_test": take(fold_test), "superfamily_test": take(sf_test)}
    protein_of = {id(r): p for r, p in zip(everything, proteins)}
    return new, len(dropped), protein_of


def full_resplit(rows, ratios, lookup, chain_key, query):
    """The whole split again, on full CATH codes: pool every row and run split_rows.

    The rows' fold_label and superfamily_label become the full codes of their CATH
    domain ("1.10.8", "1.10.8.10"), as a run from scratch now stores them.
    """
    everything = [r for split in SPLITS for r in rows[split]]
    families = [lookup(r, chain_key, query) for r in everything]
    missing = sum(f is None for f in families)
    if missing:
        raise SystemExit(f"{missing} rows have no CATH family; cannot split them by full codes")
    for row, family in zip(everything, families):
        parts = family.split(".")
        row["fold_label"], row["superfamily_label"] = ".".join(parts[:3]), ".".join(parts[:4])
    proteins = protein_groups([protein_keys(r) for r in everything])
    train, valid, fold_test, sf_test, dropped = split_rows(
        [r["fold_label"] for r in everything], [r["superfamily_label"] for r in everything], proteins,
        *ratios, seed=SEED)
    take = lambda idx: [everything[i] for i in idx.tolist()]  # noqa: E731
    new = {"train": take(train), "validation": take(valid), "fold_test": take(fold_test),
           "superfamily_test": take(sf_test)}
    return new, len(dropped), {id(r): p for r, p in zip(everything, proteins)}


def save(rows, path):
    """Write through a temporary file, so a hard-linked copy of `path` is never overwritten."""
    torch.save(rows, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True,
                        help="the release's data/ folder (holds CATH/, functional/, physicochemical/)")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--dry_run", action="store_true", help="print the effect, write nothing")
    parser.add_argument("--full_cath_codes", action="store_true",
                        help="redo the whole split (fold level too) on full CATH codes; changes fold_test")
    args = parser.parse_args()

    lookup = FamilyLookup(os.path.join(args.data_dir, "CATH")) if args.full_cath_codes else None
    table = []
    for task in args.tasks:
        folder, prefix, chain_key, query, *ratios = TASKS[task]
        paths = {split: os.path.join(args.data_dir, folder, f"{prefix}_{split}") for split in SPLITS}
        rows = {}
        for split, path in paths.items():
            source = path + BACKUP_SUFFIX if os.path.exists(path + BACKUP_SUFFIX) else path
            rows[split] = torch.load(source, weights_only=False)
            print(f"{task} {split}: {len(rows[split])} rows from {source}", flush=True)

        if args.full_cath_codes:
            new, dropped, protein_of = full_resplit(rows, ratios, lookup, chain_key, query)
        else:
            new, dropped, protein_of = resplit(rows, ratios[1:])
        prots = {s: {protein_of[id(r)] for r in new[s]} for s in SPLITS}
        shared = max(len(prots[a] & prots[b]) for a, b in itertools.combinations(SPLITS, 2))
        seqs = {r["pdb_chain"].sequence for r in new["train"]}
        old_seqs = {r["pdb_chain"].sequence for r in rows["train"]}
        same_seq = {s: (sum(r["pdb_chain"].sequence in old_seqs for r in rows[s]),
                        sum(r["pdb_chain"].sequence in seqs for r in new[s])) for s in SPLITS[1:]}
        table.append((task, {s: len(rows[s]) for s in SPLITS}, {s: len(new[s]) for s in SPLITS},
                      dropped, shared, same_seq))

        if not args.dry_run:
            for split, path in paths.items():
                if not os.path.exists(path + BACKUP_SUFFIX):
                    os.rename(path, path + BACKUP_SUFFIX)
                save(new[split], path)
            caches = sorted(c for path in paths.values() for c in glob.glob(path + "_*tokenized*"))
            if caches:
                print(f"{task}: delete these tokenized caches, they hold the old split:\n  " + "\n  ".join(caches))

    print("\n| Task | train | validation | fold_test | superfamily_test | dropped | proteins in two splits | "
          "rows with a train sequence (validation / fold_test / superfamily_test) |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for task, old, new, dropped, shared, same_seq in table:
        cell = lambda s: f"{old[s]} → {new[s]}"  # noqa: E731
        seq = " / ".join(f"{a} → {b}" for a, b in same_seq.values())
        print(f"| {task} | {cell('train')} | {cell('validation')} | {cell('fold_test')} | "
              f"{cell('superfamily_test')} | {dropped} | {shared} | {seq} |")
    if args.dry_run:
        print("\nDry run: nothing written.")


if __name__ == "__main__":
    main()
