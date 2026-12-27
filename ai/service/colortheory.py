"""Color-wheel palette scoring used by Wardrobe Insights.

The rules and thresholds are starting points that have not been tuned on user feedback."""
import colorsys

# base score of a palette by its scheme
SCHEME_BASE = {
    'neutral': 86, 'accent': 90, 'monochromatic': 86, 'analogous': 88, 'complementary': 82,
    'split-complementary': 78, 'triadic': 72, 'contrasting': 68, 'multicolor': 45,
}
SCHEME_REASON = {
    'neutral': 'All neutral colors, so they go with almost anything.',
    'accent': 'One color on a neutral base: simple and hard to get wrong.',
    'monochromatic': 'The same color family in different shades: a calm, tonal look.',
    'analogous': 'Neighboring colors on the color wheel blend smoothly.',
    'complementary': 'Opposite colors on the color wheel make each other stand out.',
    'split-complementary': 'A main color with the two colors beside its opposite: lively but still balanced.',
    'triadic': 'Three evenly spaced colors: playful. It works best when one color dominates.',
    'contrasting': 'Colors a fair distance apart on the wheel: more contrast than neighbors, less harmony than opposites. It works best if one of them is muted.',
    'multicolor': 'Several unrelated bright colors at once. Try keeping one bright color and making the rest neutral.',
}

SCHEME_REASON_MS = {
    'neutral': 'Semua warna neutral, jadi mudah dipadankan dengan hampir apa sahaja.',
    'accent': 'Satu warna di atas asas neutral: ringkas dan sukar tersilap.',
    'monochromatic': 'Satu keluarga warna dalam rona berbeza: gaya tenang dan sekata.',
    'analogous': 'Warna bersebelahan pada roda warna bergabung dengan lembut.',
    'complementary': 'Warna bertentangan pada roda warna saling menonjolkan satu sama lain.',
    'split-complementary': 'Satu warna utama dengan dua warna di sebelah lawannya: meriah tetapi masih seimbang.',
    'triadic': 'Tiga warna yang jaraknya sama: ceria. Lebih menjadi jika satu warna yang menonjol.',
    'contrasting': 'Warna yang agak jauh pada roda warna: lebih kontras, kurang harmoni. Lebih menjadi jika satu warna dilembutkan.',
    'multicolor': 'Beberapa warna terang yang tidak berkaitan. Cuba kekalkan satu warna terang dan jadikan yang lain neutral.',
}


def _rgb(hex_color):
    h = hex_color.lstrip('#')
    if len(h) == 3:
        h = ''.join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def valid_hex(value):
    try:
        _rgb(value)
        return isinstance(value, str) and len(value.lstrip('#')) in (3, 6)
    except (ValueError, TypeError, AttributeError):
        return False


def hls(hex_color):
    r, g, b = (v / 255 for v in _rgb(hex_color))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return h * 360, s, l


def is_neutral(hex_color):
    """Black, white, grey, beige/cream/camel/brown and navy count as neutrals in fashion."""
    h, s, l = hls(hex_color)
    if s < 0.14 or l < 0.10 or l > 0.93:
        return True
    if 15 <= h <= 55 and s < 0.55:                    # beige, cream, camel, tan, brown
        return True
    if 195 <= h <= 255 and l < 0.28:                  # navy and very dark blue
        return True
    return False


def hue_gap(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def scheme_of(colors):
    hues = [hls(c)[0] for c in colors if not is_neutral(c)]
    if not hues:
        return 'neutral'
    if len(hues) == 1:
        return 'accent'
    gaps = [hue_gap(a, b) for i, a in enumerate(hues) for b in hues[i + 1:]]
    widest = max(gaps)
    if widest <= 15:
        return 'monochromatic'
    if widest <= 60:
        return 'analogous'
    if len(hues) == 2:
        return 'complementary' if widest >= 150 else 'contrasting'
    if len(hues) == 3 and all(90 <= g <= 150 for g in gaps):
        return 'triadic'
    for h in hues:                                     # one color and two near its opposite
        rest = [x for x in hues if x is not h]
        if rest and all(120 <= hue_gap(h, x) <= 180 for x in rest) and max(hue_gap(rest[0], x) for x in rest) <= 60:
            return 'split-complementary'
    return 'multicolor'


def score_palette(colors, lang='en'):
    """Score a list of hex colors and return its scheme and a short reason.

    lang='ms' writes the reason in Bahasa Melayu.
    """
    ms = lang == 'ms'
    colors = [c for c in colors if valid_hex(c)]
    if not colors:
        return {'score': 0, 'scheme': 'neutral', 'reason': 'Tiada warna untuk dibandingkan.' if ms else 'No colors to compare.'}
    scheme = scheme_of(colors)
    score = float(SCHEME_BASE[scheme])
    chromatic = [c for c in colors if not is_neutral(c)]
    has_anchor = len(chromatic) < len(colors)
    if chromatic and has_anchor:
        score += 6                                      # a neutral piece calms the colorful ones
    sats = [hls(c)[1] for c in chromatic]
    if len(chromatic) >= 2 and sum(sats) / len(sats) > 0.75:
        score -= 8                                      # two loud colors fight
    reason = (SCHEME_REASON_MS if ms else SCHEME_REASON)[scheme]
    if scheme != 'neutral' and chromatic and has_anchor and scheme not in ('contrasting', 'multicolor'):
        reason += ' Satu helai neutral menyeimbangkannya.' if ms else ' A neutral piece keeps it grounded.'

    return {'score': int(round(max(0, min(100, score)))), 'scheme': scheme, 'reason': reason}
