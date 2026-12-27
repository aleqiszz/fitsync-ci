"""Run with:  python test_colortheory.py   (no AI models needed)"""
import colortheory as C


def test_schemes():
    assert C.scheme_of(['#000000', '#ffffff']) == 'neutral'
    assert C.scheme_of(['#1f3a93', '#d4a373']) == 'accent'              # one color on a neutral base
    assert C.scheme_of(['#2b4c9b', '#e08a1e']) == 'complementary'
    assert C.scheme_of(['#2b4c9b', '#3f8fd4']) == 'monochromatic'
    assert C.scheme_of(['#e8c53a', '#9b59b6', '#2ecc71']) == 'triadic'
    assert C.scheme_of(['#c0392b', '#27ae60', '#2b4c9b']) == 'multicolor'


def test_scores_order():
    safe = C.score_palette(['#1b2a4a', '#e8d5b0'])['score']
    loud = C.score_palette(['#c0392b', '#27ae60', '#2b4c9b'])['score']
    assert safe > loud


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
