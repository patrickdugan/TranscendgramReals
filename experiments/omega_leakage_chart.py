"""Static plot of first ties. Plotting never enters an optimization or certificate."""

from fractions import Fraction as F


def chart(data):
    def x(b):
        return 88+308*float(b)

    def y(r):
        return 366-8000*(float(r)-0.018)

    blue, rust = "#075e7c", "#b34518"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 450" role="img">',
           '<title>First TV tie by adversarial information budget</title>',
           '<desc>Specialist with one-bit edits falls from 4.6875% to 1.9231%. '
           'Direct with extension falls to 3.4091%. The series overlap at small budgets.</desc>',
           '<rect width="920" height="450" fill="#f9fbfc"/>',
           '<g font-family="Segoe UI, sans-serif" font-size="15" fill="#203845">',
           '<text x="38" y="39" font-size="23" font-weight="600">TV at the first tie</text>',
           f'<circle cx="459" cy="33" r="5" fill="{blue}"/>',
           '<text x="473" y="38">Specialist ±1 bit</text>',
           f'<rect x="666" y="27" width="12" height="12" fill="{rust}"/>',
           '<text x="687" y="38">Direct with extension</text>']
    for i in range(4, 11):
        yy = y(i/200)
        out.extend([f'<path d="M88 {yy:.2f}h770" stroke="#d4dfe4"/>',
                    f'<text x="76" y="{yy+5:.2f}" text-anchor="end">{i/2:g}%</text>'])
    for i in range(6):
        out.append(f'<text x="{x(i/2)}" y="390" text-anchor="middle">{i/2:g}</text>')
    out.extend(['<text x="473" y="425" text-anchor="middle">Information budget (bits)</text>',
                f'<path d="M{x(1)} 110V366" stroke="#90a4ae" stroke-dasharray="4 5"/>'])
    for name, color in (("direct_extend", rust), ("specialist_pm1", blue)):
        case = next(c for c in data["cases"] if c["name"] == name)
        points = [(F(pair[0]["bits"]), sum(F(p["radius"]) for p in pair)/len(pair))
                  for pair in case["boundaries"]]
        coords = " ".join(f"{x(b):.2f},{y(r):.2f}" for b, r in points)
        out.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        for b, r in points:
            xx, yy = x(b), y(r)
            if color == blue:
                out.append(f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="4.7" fill="{color}"/>')
            else:
                out.append(f'<rect x="{xx-6.5:.2f}" y="{yy-6.5:.2f}" width="13" height="13" '
                           f'fill="#f9fbfc" stroke="{color}" stroke-width="2.5"/>')
            if b == 1:
                dy = -17 if color == rust else 29
                out.append(f'<text x="{xx}" y="{yy+dy:.2f}" text-anchor="middle" fill="{color}" '
                           f'font-weight="600">{float(r)*100:.3f}%</text>')
    return "\n".join(out+["</g>", "</svg>", ""])
