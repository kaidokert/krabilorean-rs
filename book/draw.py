"""Run `python3 book/draw.py` to rebuild the SVGs in `book/src/figures/`. No dependencies."""
from pathlib import Path
from html import escape
from math import pi
from cmath import exp

out = Path(__file__).parent / 'src' / 'figures'
out.mkdir(parents=True, exist_ok=True)
ink = '#12374A'
teal = '#008780'
mint = '#A3E6D3'
red = '#E85740'
gold = '#FFCF66'
pale = '#D7E5E8'
samples = [1, 3, 5, 3] * 4
cards = []
parts = []


def add(s):
    parts.append(s)


def line(points, c=ink, w=4, dash=''):
    p = ' '.join(f'{x},{y}' for x, y in points)
    add(f'<polyline points="{p}" fill="none" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')


def dot(x, y, c=gold, r=6):
    add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{ink}" stroke-width="2.5"/>')


def box(x, y, w, h, c, r=6):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')


def label(x, y, s, size=19, c=ink):
    add(f'<text x="{x}" y="{y}" text-anchor="middle" fill="{c}" font-family="Trebuchet MS,Arial,sans-serif" font-size="{size}" font-weight="bold">{escape(s)}</text>')


def signal(seq, mid=140, scale=19):
    return [(40 + i * 320 / (len(seq) - 1), mid - (v - 3) * scale) for i, v in enumerate(seq)]


def trace(p, c=teal):
    line(p, c, 5)
    for x, y in p:
        dot(x, y, 'white', 4)


def start(title):
    parts.clear()
    box(0, 0, 400, 260, '#FFF9EF', 22)
    label(200, 42, title, 27)


def svg(s, w=400, h=260):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" stroke-linejoin="round" stroke-linecap="round">{s}</svg>'


def save(name, caption, in_overview=True):
    label(200, 235, caption)
    panel = ''.join(parts)
    if in_overview:
        cards.append(panel)
    (out / (name + '.svg')).write_text(svg(panel), encoding='utf-8')


start('Mean')
trace(signal(samples[:8]))
line([(25, 140), (375, 140)], red, 3, '7 7')
label(200, 83, 'average level', 17, teal)
save('mean', '24 ÷ 8 = 3')

start('Distribution')
for x, val, count, col in [(110, '1', 1, teal), (200, '3', 2, red), (290, '5', 1, teal)]:
    h = count * 46
    box(x - 28, 178 - h, 56, h, col, 8)
    label(x, 170 - h, str(count), 18, ink)
    label(x, 202, val, 18, ink)
line([(54, 179), (346, 179)], ink, 2)
label(200, 66, 'mode', 17, red)
save('distributions', 'One 1, two 3s, one 5', in_overview=False)

start('Threshold runs')
p = signal(samples[:9])
for i in (1, 5):
    box(p[i][0] - 16, 72, 112, 87, mint, 15)
    line([(p[i][0], 87), (p[i][0], 80), (p[i + 2][0], 80), (p[i + 2][0], 87)], ink, 2)
line([(24, 159), (376, 159)], red, 3, '7 7')
trace(p)
for x, y in p:
    if y < 159:
        dot(x, y)
save('runs', '3 in a row above 2')

start('Lag correlation')
p = signal(samples[:12], 104, 11)
q = signal(samples[4:], 175, 11)
for a, b in zip(p, q):
    line([a, b], pale, 3, '4 5')
trace(p)
trace(q, red)
label(200, 71, 'samples 1–12', 15)
label(200, 149, 'samples 5–16', 15)
save('lag', 'Shift by 4 and the peaks line up')

start('Motif entropy')
for j, v in enumerate('LHHHL'):
    x = 56 + j * 72
    box(x - 24, 70, 48, 46, mint if v == 'H' else gold, 12)
    label(x, 102, v, 25)
    if j < 4:
        line([(x, 123), (x + 36, 148), (x + 72, 123)], ink, 2)
        box(x + 6, 148, 60, 42, '#FFC1A8' if j in (1, 2) else pale, 10)
        label(x + 36, 176, ['LH', 'HH', 'HH', 'HL'][j], 20)
save('motifs', 'Count overlapping pairs')

start('Power spectrum')
power = [abs(sum((v - 3) * exp(-2j * pi * k * n / 16) for n, v in enumerate(samples))) ** 2 for k in range(1, 9)]
for i, v in enumerate(power):
    x = 60 + i * 40
    h = 106 * v / max(power)
    box(x - 12, 180 - max(4, h), 24, max(4, h), red if h > 1 else teal, 4)
    label(x, 202, str(i + 1), 16)
line([(36, 181), (364, 181)], ink, 2)
label(277, 104, 'bin 4', 22)
line([(243, 99), (207, 99), (215, 92)], ink, 2)
save('power', '4 cycles in 16 samples')

start('Higuchi dimension')
p = signal(samples[:13], 101, 10)
q = signal(samples[:13], 183, 10)
trace(p)
line(q, pale, 3)
trace(q[::2], red)
label(200, 72, 'every sample', 16)
label(200, 147, 'every second sample', 16)
save('higuchi', 'Compare paths at different strides')

(out / 'overview.svg').write_text(
    svg(''.join(f'<g transform="translate({414 * (i % 3)} {274 * (i // 3)})">{s}</g>' for i, s in enumerate(cards)), 1228, 534),
    encoding='utf-8',
)
