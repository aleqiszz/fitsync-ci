import argparse
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import train_itemtypes as T


def test_outfit_item_ids_are_reproducible():
    outfits = [
        {'items': [{'item_id': 'a'}]},
        {'items': [{'item_id': 'b'}]},
        {'items': [{'item_id': 'c'}]},
    ]
    args = argparse.Namespace(subset='disjoint', seed=42, outfits=2)

    with patch.object(T, 'hub_json', side_effect=lambda _: json.loads(json.dumps(outfits))):
        first = T.outfit_item_ids(args)
    with patch.object(T, 'hub_json', side_effect=lambda _: json.loads(json.dumps(outfits))):
        second = T.outfit_item_ids(args)

    assert first == second
    assert len(first) == 2


def test_embed_wanted_streams_and_caches_embeddings():
    class FakeImage:
        def convert(self, mode):
            return self

    class FakeEmbedder:
        def images(self, images):
            return np.ones((len(images), 512), dtype=np.float32)

    splits = {
        'train': [{'item_id': 'one', 'image': FakeImage()}],
        'validation': [{'item_id': 'two', 'image': FakeImage()}],
        'test': [],
    }
    datasets = types.ModuleType('datasets')
    datasets.load_dataset = lambda repo, subset, split, streaming: splits[split]
    pil = types.ModuleType('PIL')
    pil.Image = types.SimpleNamespace()

    with tempfile.TemporaryDirectory() as out:
        args = argparse.Namespace(out=out, subset='disjoint', outfits=2, seed=42)
        with patch.dict(sys.modules, {'datasets': datasets, 'PIL': pil}):
            embeddings = T.embed_wanted(args, {'one', 'two'}, FakeEmbedder())

        assert set(embeddings) == {'one', 'two'}
        cache = os.path.join(out, 'polyvore_itemtype_emb_disjoint_2_42.npz')
        assert os.path.exists(cache)
        with np.load(cache, allow_pickle=True) as saved:
            assert set(saved['ids'].astype(str)) == {'one', 'two'}
            assert saved['X'].shape == (2, 512)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
