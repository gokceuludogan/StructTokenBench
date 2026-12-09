"""Protein-level splitting helpers for BaseDataset.splitting_dataset.

A row of a task is one chain with one region (InterPro), one binding site
(BioLiP2), and so on, so a chain can have several rows, and the same protein
can appear as several chains (PDB entries of the same UniProt protein,
identical chains of one entry). These helpers group rows by protein, so that a
protein is never on both sides of a split.
"""

from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import train_test_split

# fields that hold a row's sequence in the different datasets
SEQUENCE_FIELDS = ("receptor_seq", "annot_seq", "sequence", "primary")


def protein_keys(row):
    """The keys that identify a row's protein.

    Its UniProt accession, its sequence(s), and, when it has neither, its PDB
    chain. Rows that share any key are the same protein (`protein_groups`).
    """
    keys = []
    uniprot = row.get("uniprot_id")
    if isinstance(uniprot, str) and uniprot.strip() not in ("", "nan"):
        keys.append("uniprot:" + uniprot.strip())
    for field in SEQUENCE_FIELDS:
        if isinstance(row.get(field), str) and row[field]:
            keys.append("seq:" + row[field])
    if row.get("annot_df") is not None and "seq" in getattr(row["annot_df"], "columns", []):  # ATLAS
        keys.append("seq:" + "".join(row["annot_df"]["seq"].values))
    chain = row.get("pdb_chain")
    if chain is not None and getattr(chain, "sequence", None):
        keys.append("seq:" + chain.sequence)
    if not keys:
        keys.append(f"chain:{row.get('pdb_id')}_{row.get('chain_id')}")
    return keys


def protein_groups(keys):
    """One protein label per row: rows that share any key get the same label.

    `keys` holds the keys of each row (`protein_keys`). The label of a group is
    its smallest key, so labels do not depend on the order of the rows.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row_keys in keys:
        for key in row_keys[1:]:
            a, b = find(row_keys[0]), find(key)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.array([find(row_keys[0]) for row_keys in keys], dtype=object)


def holdout_groups(groups, test_size, seed):
    """Split items into train and test by group, so that no group is on both sides.

    `groups` holds one label per item, e.g. the protein of each row.
    `test_size` is the fraction of the groups (not of the items) that goes to test.
    Returns two arrays of positions into `groups`: (train, test). If `test_size`
    of the groups rounds down to 0, every item goes to train. The groups are
    sorted before splitting, so the result depends neither on the order of the
    items nor on Python's string hashing.
    """
    groups = np.asarray(groups, dtype=object)
    vocab = sorted(set(groups.tolist()))
    if int(len(vocab) * test_size) == 0:
        return np.arange(len(groups)), np.array([], dtype=int)
    _, test_vocab = train_test_split(vocab, test_size=test_size, random_state=seed)
    test_vocab = set(test_vocab)
    is_test = np.array([g in test_vocab for g in groups.tolist()], dtype=bool)
    return (~is_test).nonzero()[0], is_test.nonzero()[0]


def holdout_proteins(superfamilies, proteins, test_size, seed):
    """The superfamily-level split: in each superfamily, `test_size` of its proteins go to test.

    `superfamilies` and `proteins` (`protein_groups`) hold one label per row. A
    protein whose rows fall in several superfamilies counts in the one holding
    most of its rows (ties: the smallest label), and all its rows go to the same
    side. As in the fold-level split, a superfamily whose `test_size` of
    proteins rounds down to 0 stays in train. Returns two arrays of positions:
    (train, test).
    """
    superfamilies = np.asarray(superfamilies).tolist()
    proteins = np.asarray(proteins, dtype=object).tolist()
    counts = defaultdict(Counter)
    for sf, protein in zip(superfamilies, proteins):
        counts[protein][sf] += 1
    home = {p: min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0] for p, c in counts.items()}
    members = defaultdict(list)
    for protein, sf in home.items():
        members[sf].append(protein)
    test = set()
    for sf in sorted(members):
        candidates = sorted(members[sf])
        if int(len(candidates) * test_size) > 0:
            _, held_out = train_test_split(candidates, test_size=test_size, random_state=seed)
            test.update(held_out)
    is_test = np.array([p in test for p in proteins], dtype=bool)
    return (~is_test).nonzero()[0], is_test.nonzero()[0]


def drop_straddling(train_indices, test_indices, proteins):
    """Keep each protein on one side of a split that was made by another label.

    The fold-level split holds out superfamilies, and a protein whose PDB
    entries were matched to domains of different superfamilies (a multi-domain
    protein) can land on both sides. Such a protein keeps the side holding more
    of its rows (ties: train), and its rows on the other side are dropped.
    `proteins` holds one label per row of the whole dataset. Returns
    (train_indices, test_indices, dropped_indices).
    """
    train_indices, test_indices = np.asarray(train_indices, dtype=int), np.asarray(test_indices, dtype=int)
    n_train, n_test = Counter(proteins[train_indices].tolist()), Counter(proteins[test_indices].tolist())
    both = set(n_train) & set(n_test)
    drop_test = {p for p in both if n_train[p] >= n_test[p]}
    drop_train = both - drop_test
    keep_train = np.array([p not in drop_train for p in proteins[train_indices].tolist()], dtype=bool)
    keep_test = np.array([p not in drop_test for p in proteins[test_indices].tolist()], dtype=bool)
    dropped = np.concatenate([train_indices[~keep_train], test_indices[~keep_test]])
    return train_indices[keep_train], test_indices[keep_test], dropped
