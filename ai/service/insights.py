"""Wardrobe insights and smart shopping.

Three jobs:
  analyze()        - what you wear, what you don't, and what is missing from the wardrobe.
  shopping_check() - "I am thinking of buying this": does it fit with what you own?
  Both use color theory to decide which pieces go together and Fashion-CLIP embeddings to spot near-duplicates.

Honest note: the "goes with" rule is color theory + a dress-code check + a no-two-patterns rule.
It is not a trained model, and every threshold below is a starting point that has not been tuned on user feedback.
"""
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np

import colortheory

# Part 2 fuzzy inference systems live in ci/part2_fuzzy/fuzzy.py (one copy, shared with the CI notebooks)
_FUZZY_DIR = Path(__file__).resolve().parents[2] / 'ci' / 'part2_fuzzy'
if str(_FUZZY_DIR) not in sys.path:
    sys.path.insert(0, str(_FUZZY_DIR))
import fuzzy  # noqa: E402

# Part 3 genetic algorithm lives in ci/part3_ga/ga.py (one copy, shared with the CI notebooks)
_GA_DIR = Path(__file__).resolve().parents[2] / 'ci' / 'part3_ga'
if str(_GA_DIR) not in sys.path:
    sys.path.insert(0, str(_GA_DIR))
import ga  # noqa: E402


# ---- thresholds (starting points) ----
PAIR_OK = 72                 # color score at or above this counts as "goes with"
FORMALITY_GAP_OK = 1         # dress codes more than 1 level apart do not go together
NEW_DAYS = 30                # younger than this and never worn: just "new", not a problem
RARE_WINDOW = 90             # look at the last 90 days
RARE_MAX_WEARS = 1           # worn at most this many times in the window = rarely worn
RARE_MIN_OWNED_DAYS = 45
DUP_COSINE = 0.88            # Fashion-CLIP similarity at or above this = near-duplicate
SIMILAR_COSINE = 0.80
ORPHAN_SHARE = 0.25          # a piece that goes with fewer than this share of its partners is "hard to wear"
# Bridge from raw Fashion-CLIP cosine to the 0-1 similarity the fuzzy system expects, until the Part 1 similarity
# model replaces it: cosine 0.60 or less -> 0, 0.80 (old "similar") -> 0.5, 0.88 (old "duplicate") -> 0.7, 1.0 -> 1.
COS_FLOOR = 0.60

# which kinds of pieces a piece is worn together with
CORE_PARTNERS = {
    'top': ['bottom'],
    'bottom': ['top'],
    'dress': ['shoes', 'outerwear'],
    'outerwear': ['top', 'bottom'],
    'shoes': ['top', 'bottom', 'dress'],
    'accessory': ['top', 'bottom', 'dress'],
}
# basics that a wardrobe usually needs, used to test "what if you bought one more"
ARCHETYPES = [
    ('black', '#1a1a1a'), ('white', '#f5f5f5'), ('grey', '#8a8a8a'), ('navy', '#1f2a44'),
    ('beige', '#d8c3a5'), ('denim blue', '#4a6fa5'), ('olive', '#6b7a3a'), ('brown', '#6b4423'),
]
GAP_TARGETS = ['bottom', 'top', 'outerwear', 'shoes']
KIND_NAME = {'top': 'top', 'bottom': 'bottom', 'dress': 'dress', 'outerwear': 'jacket or coat',
             'shoes': 'pair of shoes', 'accessory': 'accessory'}
PLAIN = {'', 'plain', 'solid', None}


# ---------------- small helpers ----------------

def _day(value):
    """'2026-10-01' or '2026-10-01T10:00:00+00:00' -> date, or None."""
    if not value:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace('Z', '+00:00')).date()
    except ValueError:
        try:
            return date.fromisoformat(str(value)[:10])
        except ValueError:
            return None


def _levels(item):
    lv = item.get('formality_levels') or []
    if lv:
        return [int(v) for v in lv]
    f = item.get('formality')
    return [int(f)] if f else [3]


def _formal_ok(a, b):
    return min(abs(x - y) for x in _levels(a) for y in _levels(b)) <= FORMALITY_GAP_OK


def _patterned(item):
    return (item.get('pattern') or '') not in PLAIN


def family_of(hex_color):
    """Map a hex color to the family buckets used by Insights."""
    if not colortheory.valid_hex(hex_color or ''):
        return 'neutral'
    h, s, l = colortheory.hls(hex_color)
    mx_min = s * (1 - abs(2 * l - 1))                      # chroma
    if mx_min < 0.1 or l < 0.12 or l > 0.92:
        return 'neutral'
    if h < 15 or h >= 345:
        return 'red'
    if h < 45:
        return 'orange'
    if h < 70:
        return 'yellow'
    if h < 165:
        return 'green'
    if h < 255:
        return 'blue'
    if h < 290:
        return 'purple'
    return 'pink'


def _rgb_dist(a, b):
    ra, rb = colortheory._rgb(a), colortheory._rgb(b)
    return float(np.sqrt(sum((x - y) ** 2 for x, y in zip(ra, rb))))


_pair_cache = {}


def goes_with(a, b):
    """Do these two pieces work together? Color theory + dress code + no two patterns."""
    if not (colortheory.valid_hex(a.get('color', '')) and colortheory.valid_hex(b.get('color', ''))):
        return False
    key = (a['color'], b['color'], a.get('category'), b.get('category'))
    if key not in _pair_cache:
        _pair_cache[key] = colortheory.score_palette([a['color'], b['color']])['score']
    if _pair_cache[key] < PAIR_OK:
        return False
    if _patterned(a) and _patterned(b):
        return False
    return _formal_ok(a, b)


def _cosine(u, v):
    if not u or not v or len(u) != len(v):
        return None
    a, b = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d > 0 else None


def _partners(item, items):
    wanted = set(CORE_PARTNERS.get(item.get('category'), []))
    return [o for o in items if o.get('id') != item.get('id') and o.get('category') in wanted]


# ---------------- usage ----------------

def usage_of_rule(items, wears, today):
    """Original fixed-threshold version (kept as the Part 4 baseline). Per item: wears, last worn, status."""
    by_item = {}
    for w in wears or []:
        d = _day(w.get('worn_on'))
        if d:
            by_item.setdefault(w.get('item_id'), []).append(d)
    rows = {}
    for it in items:
        days = by_item.get(it['id'], [])
        recent = sum(1 for d in days if 0 <= (today - d).days <= RARE_WINDOW)
        total = max(int(it.get('wear_count') or 0), len(days))
        last_candidates = [d for d in days] + ([_day(it.get('last_worn_at'))] if _day(it.get('last_worn_at')) else [])
        last = max(last_candidates) if last_candidates else None
        if not days and last and 0 <= (today - last).days <= RARE_WINDOW:
            recent = 1                                    # no dated log rows, but 'last worn' is recent
        added = _day(it.get('created_at'))
        owned_days = (today - added).days if added else 9999
        if total == 0:
            status = 'new' if owned_days < NEW_DAYS else 'never'
        elif recent <= RARE_MAX_WEARS and owned_days >= RARE_MIN_OWNED_DAYS:
            status = 'rarely'
        else:
            status = 'active'
        price = it.get('price')
        rows[it['id']] = {
            'item_id': it['id'], 'status': status, 'total_wears': total, 'recent_wears': recent,
            'last_worn': last.isoformat() if last else None,
            'days_since': (today - last).days if last else None,
            'owned_days': owned_days if owned_days != 9999 else None,
            'cost_per_wear': round(float(price) / total, 2) if price and total else None,
        }
    return rows


def usage_of(items, wears, today):
    """Per item usage, with the status decided by the Part 2 Wear Insight FIS instead of fixed cut-offs.

    Days owned counts from the earliest date we know about: when the item was added, or an earlier wear
    (a piece added today but worn 183 days ago has been owned at least 183 days).
    """
    rows = usage_of_rule(items, wears, today)
    earliest = {}
    for w in wears or []:
        d = _day(w.get('worn_on'))
        if d:
            earliest[w.get('item_id')] = min(d, earliest.get(w.get('item_id'), d))
    for it in items:
        r = rows[it['id']]
        r['rule_status'] = r['status']
        known = [d for d in (earliest.get(it['id']), _day(it.get('last_worn_at'))) if d]
        owned = r['owned_days']
        if known:
            owned = max(owned or 0, (today - min(known)).days)
        r['owned_days'] = owned
        n = fuzzy.neglect_check(wear_count_90d=r['recent_wears'], days_owned=owned if owned is not None else 180)
        r['neglect'], r['neglect_label'] = n['neglect'], n['label']
        if n['label'] == 'Rarely worn':
            r['status'] = 'never' if r['total_wears'] == 0 else 'rarely'
        else:
            r['status'] = 'new' if r['total_wears'] == 0 else 'active'
    return rows


# ---------------- versatility ----------------

def versatility(items):
    """Per item: how many of its partner pieces it goes with."""
    out = {}
    for it in items:
        parts = _partners(it, items)
        ok = [p for p in parts if goes_with(it, p)]
        out[it['id']] = {'matches': len(ok), 'of': len(parts),
                         'share': round(len(ok) / len(parts), 2) if parts else None,
                         'match_ids': [p['id'] for p in ok]}
    return out


def _best_partner(item, items):
    """The partner the item scores highest with, to suggest an outfit for an unworn piece."""
    best, best_score = None, -1
    for p in _partners(item, items):
        if not goes_with(item, p):
            continue
        s = colortheory.score_palette([item['color'], p['color']])['score']
        if s > best_score:
            best, best_score = p, s
    return best


# ---------------- gaps ----------------

def _coverage(target, items):
    """How many of the pieces that a `target` kind is worn with does the best owned `target` piece go with?"""
    owned = [i for i in items if i.get('category') == target]
    partner_kinds = set(CORE_PARTNERS[target])
    partners = [i for i in items if i.get('category') in partner_kinds]
    best = 0
    for o in owned:
        best = max(best, sum(1 for p in partners if goes_with(o, p)))
    return owned, partners, best


def _archetype_gap(target, items):
    owned, partners, best_now = _coverage(target, items)
    if len(partners) < 3:
        return None
    ghost_pattern = ''
    results = []
    for name, hex_color in ARCHETYPES:
        if any(_rgb_dist(hex_color, o['color']) < 60 for o in owned if colortheory.valid_hex(o.get('color', ''))):
            continue                                              # you already own this basic
        ghost = {'id': '_ghost', 'category': target, 'color': hex_color, 'pattern': ghost_pattern, 'formality_levels': [3]}
        n = sum(1 for p in partners if goes_with({**ghost, 'formality_levels': _levels(p)}, p))   # judged on color, not dress code
        results.append((n, name, hex_color))
    if not results:
        return None
    n, name, hex_color = max(results, key=lambda r: (r[0], -[x[0] for x in ARCHETYPES].index(r[1])))   # ties: earlier basic wins
    if n >= max(3, int(0.5 * len(partners))) and n - best_now >= 2:
        return {
            'kind': 'basic', 'severity': 'high' if best_now <= 0.3 * len(partners) else 'medium',
            'title': f'A {name} {KIND_NAME[target]} would work with a lot of your wardrobe',
            'detail': f'It would go with {n} of your {len(partners)} {"/".join(CORE_PARTNERS[target])} pieces. '
                      f'Your best {KIND_NAME[target]} today goes with {best_now}.',
            'suggest': {'category': target, 'color': hex_color, 'color_name': name, 'matches': n, 'of': len(partners)},
        }
    return None


def find_gaps(items):
    gaps = []
    cats = {c: [i for i in items if i.get('category') == c] for c in ('top', 'bottom', 'dress', 'outerwear', 'shoes', 'accessory')}
    if len(items) < 4:
        return [{'kind': 'size', 'severity': 'low', 'title': 'Add more pieces for better insights',
                 'detail': 'Insights get useful from about 8 items. Add the clothes you wear most first.', 'suggest': None}]

    # 1. missing kinds
    if not cats['shoes']:
        gaps.append({'kind': 'missing', 'severity': 'high', 'title': 'No shoes in your wardrobe',
                     'detail': 'Outfits are not complete without shoes. Add the pairs you wear.', 'suggest': {'category': 'shoes'}})
    if not cats['bottom'] and not cats['dress']:
        gaps.append({'kind': 'missing', 'severity': 'high', 'title': 'No bottoms or dresses',
                     'detail': 'Tops need something to go with.', 'suggest': {'category': 'bottom'}})
    if not cats['top'] and not cats['dress']:
        gaps.append({'kind': 'missing', 'severity': 'high', 'title': 'No tops or dresses',
                     'detail': 'Bottoms need something to go with.', 'suggest': {'category': 'top'}})
    if len(items) >= 8 and not cats['outerwear']:
        gaps.append({'kind': 'missing', 'severity': 'medium', 'title': 'No jackets or coats',
                     'detail': 'Outerwear covers cold and rainy days and finishes an outfit.', 'suggest': {'category': 'outerwear'}})

    # 2. "one more basic would unlock many outfits" (the neutral-bottom case)
    for target in GAP_TARGETS:
        g = _archetype_gap(target, items)
        if g:
            gaps.append(g)

    # 3. dress codes
    clothes = [i for i in items if i['category'] in ('top', 'bottom', 'dress', 'outerwear')]
    if len(clothes) >= 6:
        if not any(max(_levels(i)) >= 4 for i in clothes):
            gaps.append({'kind': 'formality', 'severity': 'medium', 'title': 'Nothing for formal events',
                         'detail': 'None of your clothes are dressy (level 4 or 5). A formal event would be a problem.',
                         'suggest': {'category': 'top', 'formality': 4}})
        if not any(min(_levels(i)) <= 2 for i in clothes):
            gaps.append({'kind': 'formality', 'severity': 'low', 'title': 'Nothing really casual',
                         'detail': 'Everything you own is smart. Add a relaxed piece for days off.', 'suggest': {'category': 'top', 'formality': 2}})

    # 4. color balance
    if len(clothes) >= 6:
        fam = {}
        for i in clothes:
            fam[family_of(i['color'])] = fam.get(family_of(i['color']), 0) + 1
        neutrals = fam.get('neutral', 0)
        if neutrals == 0:
            gaps.append({'kind': 'color', 'severity': 'medium', 'title': 'No neutral pieces',
                         'detail': 'Every piece has a color, so they are harder to mix. A black, white, grey, navy or beige piece ties them together.',
                         'suggest': {'category': 'bottom', 'color': '#1a1a1a', 'color_name': 'black'}})
        top_fam, top_n = max(fam.items(), key=lambda kv: kv[1])
        if top_fam != 'neutral' and top_n / len(clothes) >= 0.5:
            gaps.append({'kind': 'color', 'severity': 'low', 'title': f'Mostly {top_fam}',
                         'detail': f'{top_n} of {len(clothes)} clothes are {top_fam}. Another color family would add variety.', 'suggest': None})

    # 5. seasons ('all' counts for every season)
    if len(items) >= 8:
        for s, why in (('winter', 'cold days'), ('summer', 'hot days')):
            if not any(i.get('season') in (s, 'all') for i in items if i['category'] in ('top', 'bottom', 'dress', 'outerwear')):
                gaps.append({'kind': 'season', 'severity': 'low', 'title': f'Nothing tagged for {s}',
                             'detail': f'You may not have enough for {why}. Check the season tags if that is wrong.', 'suggest': None})

    order = {'high': 0, 'medium': 1, 'low': 2}
    gaps.sort(key=lambda g: order[g['severity']])
    return gaps


# ---------------- breakdowns ----------------

def breakdowns(items):
    cat, fam, form, sea = {}, {}, {}, {}
    for i in items:
        cat[i['category']] = cat.get(i['category'], 0) + 1
        f = family_of(i['color'])
        fam[f] = fam.get(f, 0) + 1
        for lv in set(_levels(i)):
            form[str(lv)] = form.get(str(lv), 0) + 1
        sea[i.get('season') or 'all'] = sea.get(i.get('season') or 'all', 0) + 1
    return {'category': cat, 'color': fam, 'formality': form, 'season': sea}


# ---------------- the full report ----------------

def analyze(items, wears=None, today=None):
    today = _day(today) or date.today()
    items = [i for i in items if i.get('id') and i.get('category')]
    use = usage_of(items, wears, today)
    vers = versatility(items)
    by_id = {i['id']: i for i in items}

    def card(i):
        u, v = use[i['id']], vers[i['id']]
        return {**u, 'matches': v['matches'], 'of': v['of']}

    unworn = [i for i in items if use[i['id']]['status'] in ('never', 'rarely')]
    unworn_cards = []
    for i in sorted(unworn, key=lambda x: (use[x['id']]['status'] != 'never', -(use[x['id']]['days_since'] or 9999))):
        c = card(i)
        v = vers[i['id']]
        if v['of'] >= 3 and (v['share'] or 0) < ORPHAN_SHARE:
            c['why'] = f"It only goes with {v['matches']} of {v['of']} pieces, so it is hard to style."
        elif v['of'] >= 3:
            c['why'] = f"It goes with {v['matches']} of {v['of']} pieces, so you could wear it more."
        else:
            c['why'] = 'You do not have many pieces to wear it with yet.'
        bp = _best_partner(i, items)
        c['try_with'] = bp['id'] if bp else None
        unworn_cards.append(c)

    most = sorted(items, key=lambda x: (-use[x['id']]['recent_wears'], -use[x['id']]['total_wears']))
    most = [i for i in most if use[i['id']]['total_wears'] > 0][:5]

    hard = [i for i in items if vers[i['id']]['of'] >= 3 and (vers[i['id']]['share'] or 0) < ORPHAN_SHARE
            and i['category'] in ('top', 'bottom', 'outerwear', 'shoes', 'dress')]

    active = sum(1 for i in items if use[i['id']]['recent_wears'] > 0)
    total_wears = sum(u['total_wears'] for u in use.values())
    priced = [u for u in use.values() if u['cost_per_wear'] is not None]
    summary = {
        'items': len(items),
        'worn_recently': active,
        'worn_recently_share': round(active / len(items), 2) if items else 0,
        'never_worn': sum(1 for u in use.values() if u['status'] == 'never'),
        'rarely_worn': sum(1 for u in use.values() if u['status'] == 'rarely'),
        'total_wears': total_wears,
        'window_days': RARE_WINDOW,
        'avg_cost_per_wear': round(sum(u['cost_per_wear'] for u in priced) / len(priced), 2) if priced else None,
    }
    return {
        'summary': summary,
        'most_worn': [card(i) for i in most],
        'unworn': unworn_cards,
        'hard_to_wear': [{'item_id': i['id'], 'matches': vers[i['id']]['matches'], 'of': vers[i['id']]['of']} for i in hard],
        'gaps': find_gaps(items),
        'breakdown': breakdowns(items),
        'versatility': {i['id']: {'matches': vers[i['id']]['matches'], 'of': vers[i['id']]['of']} for i in items},
        'method': 'Color theory, dress code, and a no-two-patterns rule decide what goes together. A fuzzy system decides which pieces are rarely worn.',
    }


# ---------------- smart shopping ----------------

def shopping_check_rule(candidate, items, wears=None, today=None):
    """Original point-based version (kept as the Part 4 baseline)."""
    today = _day(today) or date.today()
    items = [i for i in items if i.get('id') and i.get('category') and i.get('id') != candidate.get('id')]
    cand = {**candidate, 'id': candidate.get('id') or '_candidate'}
    cat = cand.get('category')
    if cat not in CORE_PARTNERS:
        return {'verdict': 'unknown', 'score': 0, 'headline': 'Choose what kind of piece it is first.', 'reasons': [], 'matches': [],
                'duplicates': [], 'new_outfits': 0}
    use = usage_of_rule(items, wears, today)
    partners = _partners(cand, items)
    ok = [p for p in partners if goes_with(cand, p)]
    share = len(ok) / len(partners) if partners else None

    # how many top + bottom outfits it would add / support
    tops = [i for i in items if i['category'] == 'top']
    bottoms = [i for i in items if i['category'] == 'bottom']
    base_pairs = sum(1 for t in tops for b in bottoms if goes_with(t, b))
    if cat == 'top':
        new_outfits = sum(1 for b in bottoms if goes_with(cand, b))
    elif cat == 'bottom':
        new_outfits = sum(1 for t in tops if goes_with(cand, t))
    elif cat in ('outerwear', 'shoes', 'accessory'):
        new_outfits = sum(1 for t in tops for b in bottoms if goes_with(t, b) and goes_with(cand, t) and goes_with(cand, b))
    else:                                            # dress
        new_outfits = sum(1 for p in ok if p['category'] == 'shoes') or (1 if ok else 0)

    # near-duplicates
    sims = []
    for o in items:
        if o['category'] != cat:
            continue
        if cat == 'accessory' and (o.get('subtype') or None) != (cand.get('subtype') or None):
            continue
        cos = _cosine(cand.get('embedding'), o.get('embedding'))
        close_color = colortheory.valid_hex(o.get('color', '')) and colortheory.valid_hex(cand.get('color', '')) \
            and _rgb_dist(o['color'], cand['color']) < 45
        same_pattern = (o.get('pattern') or 'plain') == (cand.get('pattern') or 'plain')
        if cos is not None:
            sim = cos
            level = 'duplicate' if cos >= DUP_COSINE or (close_color and same_pattern and cos >= SIMILAR_COSINE) else \
                'similar' if cos >= SIMILAR_COSINE else None
        else:
            sim = None
            level = 'duplicate' if close_color and same_pattern else None
        if level:
            sims.append({'item_id': o['id'], 'level': level, 'similarity': round(sim, 2) if sim is not None else None,
                         'status': use[o['id']]['status'], 'total_wears': use[o['id']]['total_wears']})
    sims.sort(key=lambda s: (s['level'] != 'duplicate', -(s['similarity'] or 0)))

    # does it fill a gap?
    filled = None
    for g in find_gaps(items):
        s = g.get('suggest') or {}
        if g['kind'] == 'basic' and s.get('category') == cat and colortheory.valid_hex(cand.get('color', '')) \
                and _rgb_dist(cand['color'], s['color']) < 70:
            filled = g
            break
        if g['kind'] == 'missing' and s.get('category') == cat:
            filled = g
            break
        if g['kind'] == 'formality' and s.get('category') == cat and max(_levels(cand)) >= 4 and s.get('formality') == 4:
            filled = g
            break

    # do the pieces you already own like this get worn?
    like = [o for o in items if o['category'] == cat and family_of(o['color']) == family_of(cand.get('color'))]
    like_unworn = [o for o in like if use[o['id']]['status'] in ('never', 'rarely')]
    avg_recent = (sum(use[o['id']]['recent_wears'] for o in like) / len(like)) if like else None

    # score and reasons
    score, reasons = 50, []
    if share is not None and len(partners) >= 3:
        if share >= 0.6:
            score += 20
            reasons.append({'type': 'good', 'text': f'It goes with {len(ok)} of your {len(partners)} {"/".join(CORE_PARTNERS[cat])} pieces.'})
        elif share >= 0.3:
            score += 8
            reasons.append({'type': 'ok', 'text': f'It goes with {len(ok)} of your {len(partners)} {"/".join(CORE_PARTNERS[cat])} pieces.'})
        else:
            score -= 20
            reasons.append({'type': 'bad', 'text': f'It only goes with {len(ok)} of your {len(partners)} {"/".join(CORE_PARTNERS[cat])} pieces. You would need new pieces to wear it.'})
    elif len(partners) < 3:
        reasons.append({'type': 'ok', 'text': 'You have few pieces to match it with yet, so this check is rough.'})
    if new_outfits and cat in ('top', 'bottom', 'outerwear', 'shoes', 'accessory'):
        reasons.append({'type': 'good', 'text': f'It would work in {new_outfits} top-and-bottom outfit{"s" if new_outfits != 1 else ""} you can already make'
                        + (f' (you can make {base_pairs} now).' if base_pairs else '.')})
    if filled:
        score += 25
        reasons.append({'type': 'good', 'text': 'It fills a gap: ' + filled['title'].lower() + '.'})
    dups = [s for s in sims if s['level'] == 'duplicate']
    sim_only = [s for s in sims if s['level'] == 'similar']
    if dups:
        score -= 30
        reasons.append({'type': 'bad', 'text': f'You already own {len(dups)} very similar piece{"s" if len(dups) > 1 else ""}.'})
    elif sim_only:
        score -= 12
        reasons.append({'type': 'ok', 'text': f'You own {len(sim_only)} similar piece{"s" if len(sim_only) > 1 else ""}.'})
    if like_unworn and len(like_unworn) >= max(1, len(like) // 2):
        score -= 10
        reasons.append({'type': 'bad', 'text': f'{len(like_unworn)} of your {len(like)} {family_of(cand.get("color"))} {KIND_NAME[cat]}s are rarely or never worn.'})

    # cost per wear forecast from how often you wear similar pieces
    price_note = None
    price = cand.get('price')
    if price and avg_recent is not None and avg_recent > 0:
        per_year = avg_recent * 365 / RARE_WINDOW
        price_note = {'price': float(price), 'wears_per_year': round(per_year, 1), 'cost_per_wear_year_one': round(float(price) / per_year, 2)}
        reasons.append({'type': 'info', 'text': f'You wear similar pieces about {per_year:.0f} times a year, so it would cost about {float(price) / per_year:.2f} per wear in year one.'})

    score = int(max(0, min(100, score)))
    verdict = 'buy' if score >= 65 else 'maybe' if score >= 40 else 'skip'
    headline = {'buy': 'Good buy: it fits what you own.',
                'maybe': 'Maybe: it works, but think about it.',
                'skip': 'Probably skip: you already own something like it.' if dups
                else 'Probably skip: it does not fit what you own.'}[verdict]
    return {
        'verdict': verdict, 'score': score, 'headline': headline, 'reasons': reasons,
        'matches': [p['id'] for p in ok][:8], 'matches_count': len(ok), 'partners_count': len(partners),
        'new_outfits': new_outfits, 'base_outfits': base_pairs,
        'duplicates': sims[:4], 'fills_gap': filled['title'] if filled else None, 'price_note': price_note,
        'method': 'Rules plus Fashion-CLIP similarity. Not a trained buying model; the numbers are untuned starting points.',
    }


def _max_similarity(candidate, items):
    """Highest similarity (0-1) between the candidate and an owned piece of the same kind."""
    cat = candidate.get('category')
    best = 0.0
    for o in items:
        if o.get('id') == candidate.get('id') or o.get('category') != cat:
            continue
        if cat == 'accessory' and (o.get('subtype') or None) != (candidate.get('subtype') or None):
            continue
        cos = _cosine(candidate.get('embedding'), o.get('embedding'))
        if cos is not None:
            sim = (cos - COS_FLOOR) / (1 - COS_FLOOR)
        else:                                        # no embeddings: same color family and pattern counts as near-duplicate
            close = colortheory.valid_hex(o.get('color', '')) and colortheory.valid_hex(candidate.get('color', '')) \
                and _rgb_dist(o['color'], candidate['color']) < 45
            same_pattern = (o.get('pattern') or 'plain') == (candidate.get('pattern') or 'plain')
            sim = 0.9 if close and same_pattern else 0.0
        best = max(best, min(1.0, max(0.0, sim)))
    return best


def shopping_check(candidate, items, wears=None, today=None):
    """Smart shopping with the Part 2 Shopping FIS deciding the score and verdict.

    The rule version still supplies the context shown to the user (matches, duplicates, gaps, price note).
    """
    base = shopping_check_rule(candidate, items, wears, today)
    if base['verdict'] == 'unknown':
        return base
    sim = _max_similarity(candidate, items)
    # Versatility = how many owned pieces it goes with, as in the stylists' "goes with three / five things you own"
    # rules. For a top or bottom this equals the new outfits; for hats, shoes, jackets and dresses the old
    # "new top+bottom outfits" count was often 0 even when the piece matched many things.
    matches = base.get('matches_count', 0)
    f = fuzzy.shopping_check(similarity=sim, versatility_gain=matches)
    f['reason'] = f"{f['reason'].split(';')[0]}; goes with {matches} of your pieces." 
    score, verdict = int(round(f['suitability'])), f['verdict'].lower()
    has_dup = any(d['level'] == 'duplicate' for d in base['duplicates'])
    headline = {'buy': 'Good buy: it fits what you own.',
                'maybe': 'Maybe: it works, but think about it.',
                'skip': 'Probably skip: you already own something like it.' if has_dup or sim >= 0.7
                else 'Probably skip: it does not add much to what you own.'}[verdict]
    return {
        **base,
        'score': score, 'verdict': verdict, 'headline': headline,
        'reasons': [{'type': 'info', 'text': f['reason']}] + base['reasons'],
        'similarity': round(sim, 2),
        'rule_score': base['score'], 'rule_verdict': base['verdict'],
        'method': 'Fuzzy logic (Mamdani) weighs similarity to what you own against how many of your pieces it goes with.',
    }
def _pairwise_similarity(candidates):
    """Pairwise cosine similarity matrix (0..1) between candidate embeddings."""
    n = len(candidates)
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        u = candidates[i].get('embedding')
        if not u:
            continue
        for j in range(i + 1, n):
            v = candidates[j].get('embedding')
            if not v:
                continue
            sim = max(0.0, min(1.0, float(_cosine(u, v))))
            mat[i, j] = sim
            mat[j, i] = sim
    return mat


def optimize_shopping(candidates, items, wears=None, today=None, budget=150.0, max_picks=3, seed=42):
    """Use the Part 3 Genetic Algorithm to pick the best subset of 'considering' items within budget."""
    budget = float(budget)
    max_picks = max(1, int(max_picks)) if max_picks is not None else 3

    if not candidates:
        return {
            'selected_ids': [],
            'selected_indices': [],
            'chromosome': [],
            'fitness': 0.0,
            'total_cost': 0.0,
            'budget': budget,
            'max_picks': max_picks,
            'within_budget': True,
            'runtime_ms': 0.0,
            'candidates': [],
            'method': 'Genetic algorithm (binary chromosome, elitism, tournament selection).',
        }

    ids, vers_gains, gaps, suits, sims, prices = [], [], [], [], [], []
    candidate_notes = []

    for idx, c in enumerate(candidates):
        sc = shopping_check(c, items, wears, today)
        raw_price = c.get('price')
        has_price = raw_price is not None and float(raw_price) > 0
        price = float(raw_price) if has_price else float(ga.FALLBACK_PRICE_RM)
        sim = float(sc['similarity']) if sc.get('similarity') is not None else float(_max_similarity(c, items))
        item_id = str(c.get('id') or f'ITEM-{idx + 1:02d}')

        ids.append(item_id)
        vers_gains.append(float(sc.get('new_outfits') or 0.0))
        gaps.append(1.0 if sc.get('fills_gap') else 0.0)
        suits.append(float(sc.get('score') or 50.0))
        sims.append(sim)
        prices.append(price)

        candidate_notes.append({
            'id': item_id,
            'name': c.get('name') or 'Untitled item',
            'price': round(price, 2),
            'used_fallback_price': not has_price,
            'score': int(sc.get('score') or 0),
            'verdict': sc.get('verdict', 'unknown'),
            'new_outfits': int(sc.get('new_outfits') or 0),
            'similarity': round(sim, 2),
            'fills_gap': sc.get('fills_gap'),
        })

    arrays = {
        'item_id': np.array(ids, dtype=object),
        'versatility_gain': np.array(vers_gains, dtype=float),
        'gap_closure': np.array(gaps, dtype=float),
        'suitability': np.array(suits, dtype=float),
        'similarity_score': np.array(sims, dtype=float),
        'price': np.array(prices, dtype=float),
    }

    pairwise = _pairwise_similarity(candidates)
    res = ga.run_ga(
        arrays,
        budget=budget,
        max_picks=max_picks,
        pairwise_sim=pairwise,
        seed=seed,
    )

    selected_set = set(res['selected_items'])
    total_cost = round(sum(prices[i] for i in res['selected_indices']), 2)
    for note in candidate_notes:
        note['selected'] = note['id'] in selected_set

    return {
        'selected_ids': list(res['selected_items']),
        'selected_indices': [int(i) for i in res['selected_indices']],
        'chromosome': [int(b) for b in res['chromosome']],
        'fitness': round(float(res['fitness']), 4),
        'total_cost': total_cost,
        'budget': budget,
        'max_picks': max_picks,
        'within_budget': total_cost <= budget,
        'runtime_ms': round(float(res['runtime_ms']), 2),
        'candidates': candidate_notes,
        'method': 'Part 3 Genetic Algorithm (binary chromosome, tournament selection, one-point crossover, bit-flip mutation, elitism) optimizes Part 2 fuzzy suitability, new outfits, gap closure, redundancy, and budget.',
    }
