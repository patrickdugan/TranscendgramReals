"""Plot the recoded cases from certified interval endpoints."""


def chart(report):
    from fractions import Fraction as F

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 390" role="img">',
           '<title>Balanced gap and adaptive lower bound on specialist ±1</title>',
           '<desc>Balanced replay has a negative mean gap in all five cases. '
           'The adaptive guarantee is positive in each.</desc>',
           '<rect width="940" height="390" fill="#f8fafb"/>',
           '<g font-family="Segoe UI,sans-serif" font-size="15" fill="#193244">',
           '<text x="30" y="36" font-size="22" font-weight="600">Three uses and two draws under specialist ±1 recoding</text>',
           '<rect x="32" y="59" width="10" height="10" fill="#ae4429"/>',
           '<text x="51" y="70">Balanced upper bound</text>',
           '<circle cx="302" cy="64" r="5.5" fill="#006d69"/>',
           '<text x="316" y="70">Adaptive lower bound</text>',
           '<text x="30" y="116">TV rule</text><text x="139" y="116">TV</text>',
           '<text x="222" y="116">Bits</text>']
    for i in range(-5, 4):
        x = 672+74*i
        color = "#364d60" if i == 0 else "#d7dfe3"
        out.extend([f'<path d="M{x} 125 V331" stroke="{color}"/>',
                    f'<text x="{x}" y="115" text-anchor="middle">{i/10:g}</text>'])
    for i, row in enumerate(report["reversals"]):
        y = 144+i*42
        name = "Pooled" if row["pooled"] else "Fixed"
        a = 672+74000*float(F(row["balanced"][1]))
        b = 672+74000*float(F(row["lower"]))
        out.extend([f'<text x="30" y="{y+5}">{name}</text>',
                    f'<text x="136" y="{y+5}">{row["radius"]}</text>',
                    f'<text x="222" y="{y+5}">{row["bits"]}</text>',
                    f'<path d="M{a:.2f} {y} H{b:.2f}" stroke="#879da7" stroke-width="2"/>',
                    f'<rect x="{a-5:.2f}" y="{y-5}" width="10" height="10" fill="#ae4429"/>',
                    f'<circle cx="{b:.2f}" cy="{y}" r="5.5" fill="#006d69"/>'])
    out.extend(['<text x="576" y="364" text-anchor="middle">Mean transfer gap (percentage points)</text>',
                '</g>', '</svg>', ''])
    return "\n".join(out)
