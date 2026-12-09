import numpy as np
from sklearn.model_selection import train_test_split


def holdout_groups(groups, test_size, seed):
    """Split items into train and test by group, so that no group is on both sides.

    `groups` holds one label per item, e.g. the CATH S35 family of each row.
    `test_size` is the fraction of the groups (not of the items) that goes to test.
    Returns two arrays of positions into `groups`: (train, test). As in the
    fold-level split, if `test_size` of the groups rounds down to 0, every item
    goes to train. The groups are sorted before splitting, so the result depends
    neither on the order of the items nor on Python's string hashing.
    """
    groups = np.asarray(groups)
    vocab = sorted(set(groups.tolist()))
    if int(len(vocab) * test_size) == 0:
        return np.arange(len(groups)), np.array([], dtype=int)
    _, test_vocab = train_test_split(vocab, test_size=test_size, random_state=seed)
    is_test = np.isin(groups, test_vocab)
    return (~is_test).nonzero()[0], is_test.nonzero()[0]
