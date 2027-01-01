"""Execute the released KPGT code in its isolated CPU Python 3.7 environment."""

import os
import sys
from pathlib import Path

env = Path(sys.executable).parent
source, work = map(Path, sys.argv[1:3])
sys.path[:0] = [
    str(env / "deps"),
    str(env / "conda"),
    str(env.parent / "dgllife"),
    str(source),
]
os.environ["DGLBACKEND"] = "pytorch"
os.environ["RDBASE"] = str(env / "deps" / "rdkit")

import dgl
import networkx
import numpy as np
import rdkit
import scipy
import torch
from rdkit import Chem
from src.data import collator, featurizer
from src.data.descriptors.rdNormalizedDescriptors import RDKit2DNormalized
from src.model.light import LiGhTPredictor

assert torch.__version__.split("+")[0] == "1.10.0"
assert dgl.__version__ == "0.7.2" and networkx.__version__ == "2.2"
assert rdkit.__version__ == "2021.09.2" and scipy.__version__ == "1.7.3"
torch.set_num_threads(1)
gen = RDKit2DNormalized()
vocab = featurizer.Vocab(101, 5)
out = {}
rows = []
for index, smiles in enumerate(sys.argv[3:]):
    mol = Chem.MolFromSmiles(smiles)
    graph = featurizer.smiles_to_graph(smiles, vocab, n_virtual_nodes=2)
    fp = torch.FloatTensor(
        list(Chem.RDKFingerprint(mol, minPath=1, maxPath=7, fpSize=512))
    )
    md = torch.FloatTensor(np.nan_to_num(gen.process(smiles)[1:]))
    rows.append((smiles, graph, fp, md, torch.zeros(1)))
    fields = {
        "attention_edge_index": torch.stack(graph.edges()),
        "begin_end": graph.ndata["begin_end"],
        "bond_attr": graph.ndata["edge"],
        "node_indicator": graph.ndata["vavn"],
        "triplet_label": graph.ndata["label"],
        "path_index": graph.edata["path"],
        "virtual_path": graph.edata["vp"],
        "self_loop": graph.edata["sl"],
        "fingerprint": fp[None],
        "descriptor": md[None],
    }
    for key, value in fields.items():
        out[str(index) + "_" + key] = value.numpy().copy()

if (work / "weights.npz").is_file():
    _, batch, fp, md, _ = collator.Collator_tune()(rows)
    model = LiGhTPredictor(
        d_node_feats=137,
        d_edge_feats=14,
        d_g_feats=768,
        n_heads=12,
        n_mol_layers=12,
        d_hpath_ratio=12,
        n_node_types=vocab.vocab_size,
    ).eval()
    with np.load(work / "weights.npz", allow_pickle=False) as params:
        model.load_state_dict(
            {key: torch.from_numpy(params[key]) for key in params.files}
        )
    with torch.no_grad():
        out["features"] = model.generate_fps(batch, fp, md).numpy()
np.savez(work / "graphs.npz", **out)
