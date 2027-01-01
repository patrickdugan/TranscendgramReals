"""Receipt-driven comparison of the eleven public partitions of eleven rounds."""

from fractions import Fraction as F


def chart(data):
    colors = ("#006b72", "#b64e20")
    rows = data["balance"]
    assert len(rows) == 22

    def x(v):
        return 735+30000*float(v)

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 578" role="img">',
           '<title>Four draws over eleven rounds, two bits of total leakage</title>',
           '<desc>Only block lengths 2, 3, 3, 3 guarantee a positive gap under pooled TV. '
           'Four schedules do so under fixed TV.</desc>',
           '<rect width="940" height="578" fill="#fbfcfd"/>',
           '<g font-family="Segoe UI, sans-serif" font-size="16" fill="#192f40">',
           '<text x="34" y="40" font-weight="600" font-size="24">Replay length changes the sign of the guarantee</text>',
           '<text x="34" y="72">11 rounds, 4 draws, 2 bits total, TV 0.035</text>',
           f'<circle cx="603" cy="66" r="5.5" fill="{colors[0]}"/>',
           '<text x="617" y="72">Fixed cap</text>',
           f'<rect x="741" y="61" width="10" height="10" fill="{colors[1]}"/>',
           '<text x="762" y="72">Pooled mean</text>',
           '<rect x="22" y="99" width="896" height="34" fill="#e1f3ee"/>']
    for tick in (-1.5, -1, -0.5, 0, 0.5):
        xx = x(tick/100)
        stroke = "#627685" if tick == 0 else "#d7dfe4"
        out.append(f'<path d="M{xx:.2f} 93 V500" stroke="{stroke}" stroke-width="1.3"/>')
        out.append(f'<text x="{xx:.2f}" y="525" text-anchor="middle">{tick:g}</text>')
    for i in range(11):
        y = 116+37*i
        r = rows[10-i]
        name = "  ·  ".join(str(b[2]) for b in r["schedule"]["blocks"])
        weight = 650 if i == 0 else 400
        out.append(f'<text x="38" y="{y+5}" font-weight="{weight}">{name}</text>')
        a, b = (x(F(rows[j-i]["lower"])) for j in (10, 21))
        out.append(f'<path d="M{a:.2f} {y}H{b:.2f}" stroke="#94a7b1" stroke-width="2"/>')
        out.append(f'<circle cx="{a:.2f}" cy="{y}" r="5.5" fill="{colors[0]}"/>')
        out.append(f'<rect x="{b-5:.2f}" y="{y-5}" width="10" height="10" fill="{colors[1]}"/>')
    out.extend(['<text x="34" y="555" fill="#526572">Block lengths</text>',
                '<text x="565" y="555" text-anchor="middle">Guaranteed mean gap (percentage points)</text>',
                '</g>', '</svg>', ''])
    return "\n".join(out)
