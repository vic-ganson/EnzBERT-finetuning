"""
This module define HierarchicalTreeDistanceLoss

Cross-entropy blended with the expected EC tree distance under the model's softmax:

    L = (1 - alpha) * CE(p, y) + alpha * sum_c p_c * d(c, y)

d(c, y) is the unweighted tree distance between EC classes c and y (number of edges
through their lowest common ancestor in the EC hierarchy). Wrong predictions that stay
in the right EC subtree are penalised less than distant ones, so the softmax mass
reflects subtree confidence at each EC level (needed by the Ramaswamy OVA-Cascade
predictor, which marginalises level-4 scores up the tree).

alpha = 0 recovers plain cross-entropy, alpha = 1 is pure tree-distance minimisation.
"""
# pylint: disable=W0223
import logging
import numpy as np
import torch

NB_EC_LEVELS = 4


def parse_ec(ec_number):
    """Return the 4 level tokens of an EC number, None from the first missing level on."""
    if ec_number is None or str(ec_number).strip() in {"-", "N/A", ""}:
        return [None] * NB_EC_LEVELS
    parts = str(ec_number).strip().split(".")
    tokens = []
    for level in range(NB_EC_LEVELS):
        token = parts[level].strip() if level < len(parts) else "-"
        if token in {"-", ""} or (tokens and tokens[-1] is None):
            tokens.append(None)
        else:
            tokens.append(token)
    return tokens


def tree_distance(ec_a, ec_b):
    """Unweighted tree distance between two EC numbers."""
    tokens_a, tokens_b = parse_ec(ec_a), parse_ec(ec_b)
    depth_lca = 0
    for tok_a, tok_b in zip(tokens_a, tokens_b):
        if tok_a is None or tok_b is None or tok_a != tok_b:
            break
        depth_lca += 1
    depth_a = sum(tok is not None for tok in tokens_a)
    depth_b = sum(tok is not None for tok in tokens_b)
    return (depth_a - depth_lca) + (depth_b - depth_lca)


def build_distance_matrix(class_vocab):
    """
    [nb_classes, nb_classes] float tensor of pairwise tree distances, indexed like the
    label vocabulary ({ec_number: index}). Vectorised: O(n^2) memory, no Python loop
    over pairs, so it stays fast for the ~5k EC classes of SwissProt.
    """
    nb_classes = len(class_vocab)
    ec_by_index = [None] * nb_classes
    for ec_number, index in class_vocab.items():
        ec_by_index[index] = ec_number

    # Encode each level token as an int id, -1 when the level is absent
    token_ids = np.full((nb_classes, NB_EC_LEVELS), -1, dtype=np.int64)
    id_of_token = {}
    for index, ec_number in enumerate(ec_by_index):
        prefix = ()
        for level, token in enumerate(parse_ec(ec_number)):
            if token is None:
                break
            prefix = prefix + (token,)
            token_ids[index, level] = id_of_token.setdefault(prefix, len(id_of_token))

    depth = (token_ids >= 0).sum(axis=1)
    # Since ids encode the whole prefix, equal ids at a level <=> same subtree there
    depth_lca = np.zeros((nb_classes, nb_classes), dtype=np.int64)
    still_shared = np.ones((nb_classes, nb_classes), dtype=bool)
    for level in range(NB_EC_LEVELS):
        col = token_ids[:, level]
        still_shared &= (col[:, None] == col[None, :]) & (col[:, None] >= 0)
        depth_lca += still_shared
    distances = depth[:, None] + depth[None, :] - 2 * depth_lca
    logging.info("Built %d x %d EC tree-distance matrix", nb_classes, nb_classes)
    return torch.from_numpy(distances.astype(np.float32))


class HierarchicalTreeDistanceLoss(torch.nn.Module):
    """
    L = (1 - alpha) * CE(logits, target) + alpha * E_p[d(c, target)]
    """

    def __init__(self, class_vocab, alpha=0.4):
        super(HierarchicalTreeDistanceLoss, self).__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1, got %s" % alpha)
        self.alpha = alpha
        self.register_buffer("distance_matrix", build_distance_matrix(class_vocab))
        self.cross_entropy = torch.nn.CrossEntropyLoss()

    def forward(self, output, target):
        ce_loss = self.cross_entropy(output, target)
        probs = torch.nn.functional.softmax(output, dim=-1)
        target_distances = self.distance_matrix.to(output.device)[target]
        tree_loss = (probs * target_distances).sum(dim=-1).mean()
        return (1.0 - self.alpha) * ce_loss + self.alpha * tree_loss
