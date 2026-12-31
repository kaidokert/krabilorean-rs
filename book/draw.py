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
    (out / (name + '.svg')).write_text(svg(panel) + '\n', encoding='utf-8', newline='\n')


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
    svg(''.join(f'<g transform="translate({414 * (i % 3)} {274 * (i // 3)})">{s}</g>' for i, s in enumerate(cards)), 1228, 534) + '\n',
    encoding='utf-8',
    newline='\n',
)

# Three sensors with the same mean (and B/C with identical histograms)
def three_sensors():
    panels = []
    specs = [
        ('A: stuck', [3, 3, 3, 3, 3, 3, 3, 3], 'mean 3 · var 0', teal),
        ('B: oscillating', [1, 3, 5, 3, 1, 3, 5, 3], 'mean 3 · var 2', red),
        ('C: rising', [1, 1, 3, 3, 3, 3, 5, 5], 'mean 3 · var 2', teal),
    ]
    for title, seq, cap, col in specs:
        parts.clear()
        box(0, 0, 260, 200, '#FFF9EF', 18)
        label(130, 32, title, 20)
        line([(20, 108), (240, 108)], pale, 2, '6 6')
        pts = [(26 + i * 208 / (len(seq) - 1), 108 - (v - 3) * 20) for i, v in enumerate(seq)]
        line(pts, col, 4)
        for x, y in pts:
            dot(x, y, 'white', 4)
        label(130, 180, cap, 16, ink)
        panels.append(''.join(parts))
    body = ''.join(f'<g transform="translate({i * 274} 0)">{p}</g>' for i, p in enumerate(panels))
    (out / 'three-sensors.svg').write_text(svg(body, 808, 200) + '\n', encoding='utf-8', newline='\n')


# Delay embedding (x_t, x_{t+1}) for stuck, periodic, and noisy signals
def dynamics():
    panels = []
    # Panel 1: stuck -> single point
    parts.clear()
    box(0, 0, 260, 220, '#FFF9EF', 18)
    label(130, 32, 'Stuck -> point', 20)
    line([(42, 164), (222, 164)], pale, 2)
    line([(42, 164), (42, 54)], pale, 2)
    dot(132, 109, red, 9)
    label(130, 196, '(3, 3) repeated', 15, ink)
    panels.append(''.join(parts))

    # Panel 2: periodic 1,3,5,3 -> closed loop
    parts.clear()
    box(0, 0, 260, 220, '#FFF9EF', 18)
    label(130, 32, 'Periodic -> loop', 20)
    line([(42, 164), (222, 164)], pale, 2)
    line([(42, 164), (42, 54)], pale, 2)
    # Map value 1..5 to x: 72..192, y: 149..69
    def xy(a, b):
        return (72 + (a - 1) * 30, 149 - (b - 1) * 20)
    loop_pts = [xy(1, 3), xy(3, 5), xy(5, 3), xy(3, 1), xy(1, 3)]
    line(loop_pts, teal, 4)
    for x, y in loop_pts[:-1]:
        dot(x, y, gold, 6)
    label(130, 196, '(x_t, x_{t+1}) cycle', 15, ink)
    panels.append(''.join(parts))

    # Panel 3: noise -> cloud
    parts.clear()
    box(0, 0, 260, 220, '#FFF9EF', 18)
    label(130, 32, 'Noise -> cloud', 20)
    line([(42, 164), (222, 164)], pale, 2)
    line([(42, 164), (42, 54)], pale, 2)
    cloud = [
        (78, 142), (96, 84), (114, 128), (126, 74), (144, 148),
        (162, 92), (176, 134), (190, 78), (88, 110), (154, 114),
        (110, 96), (138, 122), (170, 68), (104, 146), (184, 112),
    ]
    for x, y in cloud:
        dot(x, y, teal, 4.5)
    label(130, 196, 'unstructured scatter', 15, ink)
    panels.append(''.join(parts))

    body = ''.join(f'<g transform="translate({i * 274} 0)">{p}</g>' for i, p in enumerate(panels))
    (out / 'dynamics.svg').write_text(svg(body, 808, 220) + '\n', encoding='utf-8', newline='\n')


three_sensors()
dynamics()


# Crate module dataflow: Samples -> online/rolling/detector -> interval/stratified/windowed/capture -> Snapshots
def architecture():
    parts.clear()
    W, H = 840, 390
    box(0, 0, W, H, '#FFF9EF', 22)

    def node(x, y, w, h, title, mod='', fill='white', stroke=ink):
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="2.2"/>')
        if mod:
            label(x + w / 2, y + 23, title, 15, ink)
            add(f'<text x="{x + w / 2}" y="{y + 42}" text-anchor="middle" fill="{teal}" font-family="Consolas,monospace" font-size="13" font-weight="bold">{escape(mod)}</text>')
        else:
            label(x + w / 2, y + h / 2 + 6, title, 16, ink)

    def arrow(x1, y1, x2, y2, c=ink):
        add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="2.2"/>')
        dx, dy = x2 - x1, y2 - y1
        dist = (dx * dx + dy * dy) ** 0.5
        if dist == 0:
            return
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        ax, ay = x2 - ux * 9, y2 - uy * 9
        p1 = f'{x2:.1f},{y2:.1f}'
        p2 = f'{ax + px * 5:.1f},{ay + py * 5:.1f}'
        p3 = f'{ax - px * 5:.1f},{ay - py * 5:.1f}'
        add(f'<polygon points="{p1} {p2} {p3}" fill="{c}"/>')

    # Dashed feature_bank group around online, rolling, interval, and windowed (excludes stratified)
    add(f'<rect x="194" y="78" width="376" height="218" rx="16" fill="none" stroke="{teal}" stroke-width="2" stroke-dasharray="7 6"/>')
    add(f'<text x="208" y="98" fill="{teal}" font-family="Consolas,monospace" font-size="13" font-weight="bold">feature_bank (per-channel coordination)</text>')

    # Top: Samples
    node(330, 18, 160, 42, 'Samples', fill=gold)

    # Row 1: online, rolling (inside feature_bank), detector (outside right)
    node(210, 114, 165, 56, 'Online statistics', 'online')
    node(392, 114, 165, 56, 'Rolling window', 'rolling')
    node(595, 114, 220, 56, 'Event detection', 'capture::ActivityDetector')

    # Row 2: stratified (outside left), interval & windowed (inside feature_bank), capture (outside right)
    node(22, 218, 154, 56, 'Per-mode strata', 'stratified')
    node(210, 218, 165, 56, 'Completed intervals', 'interval')
    node(392, 218, 165, 56, 'Windowed analysis', 'windowed')
    node(595, 218, 220, 56, 'Triggered capture', 'capture', fill='#FFF0EA', stroke=red)

    # Bottom: Snapshots
    node(210, 322, 400, 48, 'Snapshots  (caller stores, sends, or acts)', fill=mint)

    # Arrows from Samples
    arrow(375, 60, 295, 114)
    arrow(418, 60, 470, 114)
    arrow(455, 60, 690, 114)

    # Row 1 -> Row 2
    arrow(245, 170, 115, 218)  # online -> stratified
    arrow(292, 170, 292, 218)  # online -> interval
    arrow(474, 170, 474, 218)  # rolling -> windowed
    arrow(695, 170, 695, 218)  # detector -> capture

    # Direct arrow: online -> Snapshots (routed cleanly between interval and windowed)
    add(f'<polyline points="358,170 383,194 383,314" fill="none" stroke="{ink}" stroke-width="2.2"/>')
    arrow(383, 308, 383, 322)

    # capture -> windowed (completed capture implements SampleView)
    arrow(595, 246, 557, 246, red)

    # Row 2 -> Snapshots
    arrow(99, 274, 250, 322)
    arrow(292, 274, 340, 322)
    arrow(474, 274, 455, 322)
    arrow(695, 274, 545, 322)

    (out / 'architecture.svg').write_text(svg(''.join(parts), W, H) + '\n', encoding='utf-8', newline='\n')


architecture()
