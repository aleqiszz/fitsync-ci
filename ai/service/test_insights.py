"""Run:  python test_insights.py   (no model downloads needed)"""
import insights as I

TODAY = '2026-11-05'


def item(i, cat, color, **kw):
    return {'id': i, 'name': kw.pop('name', i), 'category': cat, 'color': color, 'pattern': kw.pop('pattern', 'plain'),
            'formality_levels': kw.pop('levels', [3]), 'season': 'all', 'wear_count': kw.pop('wc', 0),
            'created_at': kw.pop('added', '2026-01-01'), **kw}


# wardrobe: loud tops, only red/yellow-ish bottoms, no neutral bottom, one unworn jacket
W = [
    item('t1', 'top', '#e63946', wc=5, pattern='stripes'), item('t2', 'top', '#2a9d8f', wc=4, pattern='floral', last_worn_at='2026-10-20'), item('t3', 'top', '#f4a261', wc=3, pattern='check', last_worn_at='2026-10-15'),
    item('t4', 'top', '#264653', wc=2, last_worn_at='2026-10-10'), item('t5', 'top', '#8338ec', wc=0),
    item('b1', 'bottom', '#ff006e', wc=1, pattern='floral'), item('b2', 'bottom', '#ffbe0b', wc=0, pattern='stripes'),
    item('s1', 'shoes', '#ffffff', wc=6, last_worn_at='2026-11-02'),
    item('j1', 'outerwear', '#3a86ff', wc=0, added='2026-10-30'),
]
WEARS = [{'item_id': 't1', 'worn_on': '2026-11-01'}, {'item_id': 't1', 'worn_on': '2026-10-25'},
         {'item_id': 't2', 'worn_on': '2026-10-20'}, {'item_id': 'b1', 'worn_on': '2025-12-01'}]

r = I.analyze(W, WEARS, TODAY)
print('summary', r['summary'])
st = {u['item_id']: u['status'] for u in r['unworn']}
assert st.get('t5') == 'never' and st.get('b2') == 'never', st          # never worn, owned long enough
assert 'j1' not in st, 'a 6-day-old jacket must count as new, not unworn'
assert st.get('b1') == 'rarely', st                                     # one wear a year ago
assert r['most_worn'][0]['item_id'] == 't1'
kinds = [g['kind'] for g in r['gaps']]
print([g['title'] for g in r['gaps']])
assert 'basic' in kinds, 'should suggest a neutral basic'
basic = [g for g in r['gaps'] if g['kind'] == 'basic'][0]
assert basic['suggest']['category'] == 'bottom' and basic['suggest']['matches'] > basic['suggest']['of'] // 2

# a neutral bottom fixes it: shopping check on a black bottom beats a hot pink bottom
black = {'category': 'bottom', 'color': '#1a1a1a', 'pattern': 'plain', 'formality_levels': [3]}
pink = {'category': 'bottom', 'color': '#ff1493', 'pattern': 'plain', 'formality_levels': [3]}
a, b = I.shopping_check(black, W, WEARS, TODAY), I.shopping_check(pink, W, WEARS, TODAY)
print('black', a['score'], a['verdict'], a['headline']); print('pink', b['score'], b['verdict'], b['headline'])
assert a['score'] > b['score'] and a['verdict'] in ('buy', 'maybe')

# duplicate detection by fingerprint
emb = [1.0] + [0.0] * 511
W2 = [{**W[0], 'embedding': emb}] + W[1:]
dup = I.shopping_check({'category': 'top', 'color': '#e63946', 'pattern': 'plain', 'formality_levels': [3], 'embedding': emb}, W2, WEARS, TODAY)
assert dup['duplicates'] and dup['duplicates'][0]['level'] == 'duplicate', dup
print('duplicate ok:', dup['headline'])

# small wardrobe and bad input do not crash
assert I.analyze([], [], TODAY)['summary']['items'] == 0
assert I.analyze(W[:2], [], TODAY)['gaps'][0]['kind'] == 'size'
assert I.shopping_check({'category': 'hat'}, W, [], TODAY)['verdict'] == 'unknown'
# ---- Part 2 fuzzy integration ----
u = I.usage_of(W, WEARS, I._day(TODAY))
assert all('neglect' in r and 'neglect_label' in r and 'rule_status' in r for r in u.values())
# a piece added today but worn 183 days ago has been owned 183 days, so it is rarely worn (the old rule missed it)
old_top = item('p1', 'top', '#c1121f', wc=1, added=TODAY, pattern='dots')
u2 = I.usage_of(W + [old_top], WEARS + [{'item_id': 'p1', 'worn_on': '2026-05-06'}], I._day(TODAY))
assert u2['p1']['rule_status'] == 'active' and u2['p1']['status'] == 'rarely', u2['p1']
# verdict and score now come from the fuzzy system; the old ones are kept alongside
assert 'rule_score' in a and 'similarity' in a and a['reasons'][0]['type'] == 'info'
assert dup['verdict'] == 'skip' and dup['similarity'] == 1.0, dup['verdict']
# the rule baselines still run on their own
assert I.shopping_check_rule(black, W, WEARS, TODAY)['score'] == 95
assert I.usage_of_rule(W, WEARS, I._day(TODAY))['b1']['status'] == 'rarely'
# ---- Part 3 GA integration ----
opt = I.optimize_shopping(
    [
        {'id': 'c1', 'name': 'White Tee', 'category': 'top', 'color': '#f5f5f5', 'price': 45},
        {'id': 'c2', 'name': 'Black Pants', 'category': 'bottom', 'color': '#1a1a1a', 'price': 99.9},
        {'id': 'c3', 'name': 'Expensive Coat', 'category': 'outerwear', 'color': '#1a1a1a', 'price': 500},
    ],
    W,
    WEARS,
    TODAY,
    budget=150,
    max_picks=2,
)
assert opt['within_budget'] is True
assert opt['total_cost'] <= 150
assert len(opt['chromosome']) == 3
assert 'c3' not in opt['selected_ids']
print('ga optimize ok:', opt['selected_ids'], opt['total_cost'], opt['fitness'])


# a hat that goes with many pieces must not be skipped just because it adds no new top+bottom pairs
def piece(i, cat, color, pat='plain'):
    return {'id': i, 'name': i, 'category': cat, 'color': color, 'pattern': pat, 'formality_levels': [2, 3], 'season': 'all', 'wear_count': 1, 'created_at': '2026-01-01'}
W3 = [piece('t1', 'top', '#1a1a1a', 'stripes'), piece('t2', 'top', '#f1e3d3'), piece('t3', 'top', '#6b4f3a'), piece('t4', 'top', '#ffffff', 'stripes'),
      piece('b1', 'bottom', '#c8102e', 'floral'), piece('b2', 'bottom', '#ff8c00', 'check'), piece('d1', 'dress', '#000000')]
hat = I.shopping_check({'category': 'accessory', 'subtype': 'hat', 'color': '#8e5bb5', 'pattern': 'plain', 'formality_levels': [2]}, W3, [], TODAY)
assert hat['new_outfits'] == 0 and hat['matches_count'] >= 3 and hat['verdict'] in ('buy', 'maybe'), (hat['matches_count'], hat['verdict'])
print('all insights tests passed')
