"""Look of the website: solid safety colours, small animations and result cards.

Everything here is plain HTML, CSS and SVG shown with st.markdown, so it works offline.
(st.html would strip the SVG drawings and the style sheet.)
Colours are solid; only the animations move. Animations are switched off for
people who ask their system for reduced motion.
"""

import html

import streamlit as st

from wsm.decision import item_status

NAVY, PANEL, LINE, TEXT, MUTED = "#0F1B2D", "#17263D", "#2A3B55", "#E8EDF4", "#9AA8BC"
YELLOW, GREEN, AMBER, RED = "#FFC72C", "#2EB872", "#F28C28", "#E5484D"

CSS = f"""
<style>
@property --n {{ syntax: '<integer>'; initial-value: 0; inherits: false; }}
@keyframes fadeUp {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes bob {{ 0%, 100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-5px); }} }}
@keyframes drop {{ 0% {{ transform: translateY(-34px); opacity: 0; }} 60% {{ transform: translateY(3px); opacity: 1; }}
                  100% {{ transform: none; opacity: 1; }} }}
@keyframes grow {{ from {{ transform: scale(.6); opacity: 0; }} to {{ transform: none; opacity: 1; }} }}
@keyframes pop {{ 0% {{ transform: scale(0); }} 70% {{ transform: scale(1.2); }} 100% {{ transform: scale(1); }} }}
@keyframes blink {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: .15; }} }}
@keyframes shake {{ 0%, 100% {{ transform: rotate(0); }} 25% {{ transform: rotate(-12deg); }} 75% {{ transform: rotate(12deg); }} }}
@keyframes ring {{ from {{ transform: scale(.85); opacity: .9; }} to {{ transform: scale(1.35); opacity: 0; }} }}
@keyframes scanX {{ 0%, 100% {{ transform: translateX(-16px); }} 50% {{ transform: translateX(16px); }} }}
@keyframes scanY {{ 0% {{ top: 6%; }} 50% {{ top: 88%; }} 100% {{ top: 6%; }} }}
@keyframes count {{ from {{ --n: 0; }} }}
@keyframes slideIn {{ from {{ opacity: 0; transform: translateX(-12px); }} to {{ opacity: 1; transform: none; }} }}

/* page */
[data-testid="stHeader"] {{ background: {NAVY}; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
h1, h2, h3 {{ letter-spacing: -.01em; }}

/* buttons: lift on hover, press on click */
button[kind] {{ transition: transform .12s ease, box-shadow .12s ease; border-radius: 10px !important; }}
button[kind]:hover {{ transform: translateY(-2px); box-shadow: 0 4px 0 {LINE}; }}
button[kind]:active {{ transform: translateY(1px) scale(.96); box-shadow: 0 0 0 4px {YELLOW}55; }}
button[kind="primary"] {{ color: {NAVY} !important; font-weight: 700 !important; }}

/* upload box: dashed hi-vis border, bobbing upload icon */
[data-testid="stFileUploaderDropzone"] {{ border: 2px dashed {YELLOW}; background: {PANEL}; border-radius: 14px;
    transition: border-style .2s, transform .2s; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-style: solid; transform: scale(1.01); }}
[data-testid="stFileUploaderDropzone"] svg {{ color: {YELLOW}; animation: bob 1.6s ease-in-out infinite; }}

/* header */
.wsm-hero {{ display: flex; align-items: center; gap: 18px; padding: 8px 0 14px; border-bottom: 4px solid {YELLOW};
    margin-bottom: 8px; animation: fadeUp .5s ease both; }}
.wsm-hero svg {{ animation: bob 2.4s ease-in-out infinite; flex: none; }}
.wsm-hero h1 {{ margin: 0; padding: 0; font-size: 2.1rem; color: {TEXT}; }}
.wsm-hero p {{ margin: 2px 0 0; color: {MUTED}; }}

/* small notices */
.wsm-chip {{ display: inline-flex; align-items: center; gap: 10px; padding: 10px 14px; border-radius: 12px;
    background: {PANEL}; border: 1px solid {LINE}; animation: slideIn .35s ease both; color: {TEXT}; }}
.wsm-chip .tick {{ width: 26px; height: 26px; border-radius: 50%; background: {GREEN}; display: grid; place-items: center;
    animation: pop .45s .15s ease both; color: {NAVY}; font-weight: 800; }}

/* scanning panel while the video is analysed */
.wsm-scan {{ position: relative; display: flex; align-items: center; gap: 18px; padding: 14px 18px; border-radius: 14px;
    background: {PANEL}; border: 1px solid {LINE}; overflow: hidden; }}
.wsm-scan .beam {{ position: absolute; left: 0; right: 0; height: 3px; background: {YELLOW};
    animation: scanY 1.8s ease-in-out infinite; }}

/* banner with the overall result */
.wsm-banner {{ display: flex; align-items: center; gap: 14px; padding: 14px 18px; border-radius: 14px; color: {NAVY};
    font-weight: 700; font-size: 1.05rem; animation: fadeUp .45s ease both; margin: 6px 0 14px; }}
.wsm-banner .icon {{ width: 34px; height: 34px; border-radius: 50%; background: {NAVY}; display: grid;
    place-items: center; font-weight: 900; animation: pop .5s .2s ease both; }}

/* counters */
.wsm-stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 6px; }}
.wsm-stat {{ background: {PANEL}; border: 1px solid {LINE}; border-top: 4px solid var(--c); border-radius: 12px;
    padding: 12px 14px; animation: fadeUp .45s ease both; }}
.wsm-stat .num {{ font-size: 2rem; font-weight: 800; color: var(--c); counter-reset: n var(--n);
    animation: count 1s ease-out both; }}
.wsm-stat .num::after {{ content: counter(n); }}
.wsm-stat .lbl {{ color: {MUTED}; font-size: .9rem; }}

/* one card per worker */
.wsm-cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 14px; margin: 4px 0 18px; }}
.wsm-card {{ background: {PANEL}; border: 1px solid {LINE}; border-top: 5px solid var(--c); border-radius: 14px;
    padding: 12px 14px 14px; text-align: center; animation: fadeUp .5s ease both; transition: transform .15s; }}
.wsm-card:hover {{ transform: translateY(-4px); }}
.wsm-card .id {{ color: {MUTED}; font-size: .85rem; text-align: left; }}
.wsm-card .title {{ color: var(--c); font-weight: 800; font-size: 1.05rem; margin-top: 2px; }}
.wsm-card .sub {{ color: {MUTED}; font-size: .85rem; }}
.wsm-card svg * {{ transform-box: fill-box; transform-origin: center; }}
.wsm-card .drop {{ animation: drop .7s ease both; }}
.wsm-card .grow {{ animation: grow .5s .3s ease both; }}
.wsm-card .badge {{ animation: pop .45s .8s ease both; }}
.wsm-card .missing {{ animation: blink 1.1s ease-in-out infinite; }}
.wsm-card .alarm {{ animation: shake .5s 1s ease-in-out infinite; }}
.wsm-card .ring {{ animation: ring 1.4s ease-out infinite; }}
.wsm-card .lens {{ animation: scanX 2s ease-in-out infinite; }}

@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation: none !important; transition: none !important; }} }}
</style>
"""

HARD_HAT = f"""<svg width="58" height="58" viewBox="0 0 64 64" aria-hidden="true">
  <path d="M10 44 Q10 18 32 16 Q54 18 54 44 Z" fill="{YELLOW}"/>
  <rect x="29" y="12" width="6" height="18" rx="3" fill="{AMBER}"/>
  <rect x="4" y="43" width="56" height="7" rx="3.5" fill="{YELLOW}"/>
</svg>"""

# What each kind of result looks like: colour, title and the parts of the drawing.
KINDS = {
    "full": (GREEN, "Full PPE"),
    "partial": (RED, None),  # title says which item is missing
    "none": (RED, "No helmet, no vest"),
    "verify": (AMBER, "Verify manually"),
}


def tidy(markup):
    """One HTML block for Markdown: no indentation (it would become code) and no blank lines (they end the block)."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def show(markup, where=st):
    where.markdown(tidy(markup), unsafe_allow_html=True)


def inject_css():
    show(CSS)


def hero():
    show(f"""<div class="wsm-hero">{HARD_HAT}<div>
      <h1>Workplace Safety Monitor</h1>
      <p>Upload a construction-site video. Every worker is tracked and checked for a helmet and a vest over time.
      Results support a human safety inspector; they are not a safety guarantee.</p></div></div>""")


def uploaded_chip(name, size_bytes):
    show(f"""<div class="wsm-chip"><span class="tick">✓</span>
      <span><b>{html.escape(name)}</b> uploaded · {size_bytes / 1e6:.1f} MB · press <b>Analyse video</b></span></div>""")


def scanning_panel():
    return f"""<div class="wsm-scan"><div class="beam"></div>{figure(True, True, YELLOW, "scan")}
      <div><b>Scanning frames for workers, helmets and vests…</b><br>
      <span style="color:{MUTED}">This runs on your computer; a short clip is quickest.</span></div></div>"""


def worker_kind(worker, rules):
    """'full', 'partial', 'none' or 'verify', plus the missing items for a partial result."""
    if worker["colour"] == "green":
        return "full", []
    if worker["colour"] == "orange":
        return "verify", []
    missing = [name for name, share in (("helmet", worker["helmet_share"]), ("vest", worker["vest_share"]))
               if share is not None and item_status(share, rules["present_share"], rules["missing_share"]) == "missing"]
    return ("none" if len(missing) == 2 else "partial"), missing


def figure(has_helmet, has_vest, colour, kind):
    """A small worker drawing. Present items animate in; missing items blink as a dashed outline."""
    helmet = '<path d="M35 31 Q35 15 50 14 Q65 15 65 31 Z"/><rect x="31" y="29" width="38" height="5" rx="2.5"/>'
    vest = '<rect x="33" y="50" width="34" height="34" rx="8"/>'
    stripes = f'<rect x="33" y="64" width="34" height="3" fill="{TEXT}"/><rect x="33" y="74" width="34" height="3" fill="{TEXT}"/>'
    dashed = f'fill="none" stroke="{RED}" stroke-width="2.5" stroke-dasharray="5 4"'
    parts = [f'<rect x="33" y="50" width="34" height="38" rx="9" fill="#3A4D6B"/>',
             f'<rect x="37" y="86" width="10" height="20" rx="3" fill="{LINE}"/>',
             f'<rect x="53" y="86" width="10" height="20" rx="3" fill="{LINE}"/>',
             '<circle cx="50" cy="37" r="12" fill="#E8C9A0"/>']
    if kind == "none":
        parts.insert(0, f'<circle class="ring" cx="50" cy="60" r="44" fill="none" stroke="{RED}" stroke-width="3"/>')
    parts.append(f'<g class="grow" fill="#FF8A1F">{vest}{stripes}</g>' if has_vest else f'<g class="missing" {dashed}>{vest}</g>')
    parts.append(f'<g class="drop" fill="{YELLOW}">{helmet}</g>' if has_helmet else f'<g class="missing" {dashed}>{helmet}</g>')
    if kind == "full":
        parts.append(f'<g class="badge"><circle cx="84" cy="20" r="13" fill="{GREEN}"/>'
                     f'<path d="M77 20 l5 5 l9 -10" fill="none" stroke="{NAVY}" stroke-width="3.5" stroke-linecap="round"/></g>')
    elif kind in ("partial", "none"):
        parts.append(f'<g class="badge"><g class="alarm"><circle cx="84" cy="20" r="13" fill="{RED}"/>'
                     f'<rect x="82.5" y="12" width="3" height="10" rx="1.5" fill="{NAVY}"/>'
                     f'<circle cx="84" cy="26.5" r="1.8" fill="{NAVY}"/></g></g>')
    elif kind in ("verify", "scan"):
        parts.append(f'<g class="lens"><circle cx="50" cy="50" r="15" fill="none" stroke="{colour}" stroke-width="4"/>'
                     f'<rect x="61" y="61" width="5" height="16" rx="2.5" fill="{colour}" transform="rotate(-45 63 69)"/></g>')
    opacity = ' opacity=".9"' if kind == "verify" else ""
    return f'<svg width="110" height="118" viewBox="0 0 110 118" role="img" aria-hidden="true"{opacity}>{"".join(parts)}</svg>'


def worker_card(worker, kind, missing, delay):
    colour, title = KINDS[kind]
    if kind == "partial":
        title = f"{missing[0].capitalize()} missing" if missing else "Potential violation"
    has_helmet = kind in ("full", "verify") or (kind == "partial" and "helmet" not in missing)
    has_vest = kind in ("full", "verify") or (kind == "partial" and "vest" not in missing)
    seen = f"{worker['first_seen_s']:.0f}–{worker['last_seen_s']:.0f} s · {worker['visible_frames']} clear frames"
    return (f'<div class="wsm-card" style="--c:{colour}; animation-delay:{delay:.2f}s">'
            f'<div class="id">Worker ID {worker["worker_id"]}</div>{figure(has_helmet, has_vest, colour, kind)}'
            f'<div class="title">{title}</div><div class="sub">{seen}</div></div>')


def results(workers, rules):
    """Overall banner, animated counters and one animated card per worker."""
    kinds = [worker_kind(worker, rules) for worker in workers]
    counts = {name: sum(1 for kind, _ in kinds if kind == name) for name in ("full", "partial", "none", "verify")}
    violations = counts["partial"] + counts["none"]
    if not workers:
        banner = (MUTED, "?", "No workers were found in this video.")
    elif violations:
        banner = (RED, "!", f"{violations} worker{'s' if violations > 1 else ''} with missing PPE — see the red cards.")
    elif counts["verify"]:
        banner = (AMBER, "?", "No violations found, but some workers need a manual check.")
    else:
        banner = (GREEN, "✓", "Everyone seen is wearing a helmet and a vest.")
    colour, icon, text = banner
    stats = [("Workers tracked", len(workers), YELLOW), ("Fully equipped", counts["full"], GREEN),
             ("Missing PPE", violations, RED), ("Verify manually", counts["verify"], AMBER)]
    cards = "".join(worker_card(w, kind, missing, 0.1 * i) for i, (w, (kind, missing)) in enumerate(zip(workers, kinds)))
    show(
        f'<div class="wsm-banner" style="background:{colour}"><span class="icon" style="color:{colour}">{icon}</span>{text}</div>'
        '<div class="wsm-stats">' + "".join(
            f'<div class="wsm-stat" style="--c:{c}; animation-delay:{0.08 * i:.2f}s">'
            f'<div class="num" style="--n:{n}"></div><div class="lbl">{label}</div></div>'
            for i, (label, n, c) in enumerate(stats)) + "</div>"
        + (f'<div class="wsm-cards">{cards}</div>' if cards else ""))
