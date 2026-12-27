"""Build scene.json (the 3D basemap) from Overture Maps data.

  pip install pyarrow shapely
  python3 build_scene.py            # downloads from Overture's public S3 bucket (a few minutes)

Output is one JSON array, one record per line. Coordinates are decimetres east/north of ORIGIN.
  b building {p ring, h height m, m base m, x id of the project that replaces it}
  w water ring | g green ring | r road {p line, c width class} | n street name {t, p, a}
"""
import json, math, os, pickle, sys
from concurrent.futures import ThreadPoolExecutor
import shapely
from shapely import affinity
from shapely.ops import unary_union

RELEASE = "2026-12-16.0"
ORIGIN = (-82.6400, 27.7705)
VIEW = (-82.6605, 27.7590, -82.6235, 27.7825)  # what the model covers
KX = 111320 * math.cos(math.radians(ORIGIN[1])); KY = 110800
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, ".cache")
THEMES = dict(building="buildings", building_part="buildings", segment="transportation", water="base", land_use="base")


def fetch(kind):
    import pyarrow.compute as pc, pyarrow.fs as fs, pyarrow.parquet as pq
    s3 = fs.S3FileSystem(anonymous=True, region="us-west-2", proxy_options=os.environ.get("HTTPS_PROXY"))
    x0, y0, x1, y1 = VIEW

    def one(path):
        f = pq.ParquetFile(s3.open_input_file(path)); m = f.metadata
        ix = {m.schema.column(i).path: i for i in range(m.num_columns)}
        def hit(r):
            s = lambda c: m.row_group(r).column(ix["bbox." + c]).statistics
            return s("xmin").min < x1 and s("xmax").max > x0 and s("ymin").min < y1 and s("ymax").max > y0
        groups = [r for r in range(m.num_row_groups) if hit(r)]
        if not groups: return []
        t = f.read_row_groups(groups); b = lambda c: pc.struct_field(t["bbox"], c)
        return t.filter(pc.and_(pc.and_(pc.less(b("xmin"), x1), pc.greater(b("xmax"), x0)),
                                pc.and_(pc.less(b("ymin"), y1), pc.greater(b("ymax"), y0)))).to_pylist()
    root = f"overturemaps-us-west-2/release/{RELEASE}/theme={THEMES[kind]}/type={kind}"
    with ThreadPoolExecutor(24) as ex:
        return [r for rows in ex.map(one, [i.path for i in s3.get_file_info(fs.FileSelector(root))]) for r in rows]


def load(kind):
    path = os.path.join(CACHE, kind + ".pkl")
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        pickle.dump(fetch(kind), open(path, "wb"))
    return [(r, shapely.from_wkb(r["geometry"])) for r in pickle.load(open(path, "rb"))]


def local(g): return affinity.affine_transform(g, [KX, 0, 0, KY, -ORIGIN[0] * KX, -ORIGIN[1] * KY])
def name(r): return (r["names"] or {}).get("primary") or ""
def flat(coords): return [round(v * 10) for c in coords for v in c[:2]]
def polys(g):
    if g.geom_type == "Polygon": return [g]
    return [p for q in getattr(g, "geoms", []) for p in polys(q)]
def lines(g):
    if g.geom_type == "LineString": return [g]
    return [p for q in getattr(g, "geoms", []) for p in lines(q)]


clip = local(shapely.box(*VIEW))
out = []

# Heights Overture lacks or has as the podium only: (lon, lat) -> tower m, podium m, tower share of footprint
TOWERS = {
    (-82.6367, 27.77073): (144, 24, .36),    # Art House, 472 ft
    (-82.6361, 27.7725): (135, 22, .34),     # Ascent, 443 ft
    (-82.63476, 27.76845): (124, 20, .32),   # Saltaire, 408 ft
    (-82.6378, 27.76918): (78, 22, .45),     # Evo, 24 storeys (height estimated)
    (-82.6443, 27.77554): (62, 18, .6),      # Reflection, 18 storeys (height estimated)
}
DEFAULT = dict(hospital=16, parking=14, hotel=20, apartments=13, office=10, church=11, roof=4, garage=3, shed=3, house=5)

projects = {p["id"]: p for p in json.load(open(os.path.join(HERE, "projects.json")))}
sites = {i: local(shapely.Polygon(p["site"])) for i, p in projects.items() if not p.get("district")}


def height(r):
    h, f = r["height"], r["num_floors"]
    if f and (not h or f * 3.2 > h * 1.3): return f * 3.3
    return h or DEFAULT.get(r["class"], 5)


def add(g, h, m=0, x=None):
    for p in polys(g):
        p = shapely.geometry.polygon.orient(p.simplify(.4), 1)
        if p.area < 12: continue
        rec = dict(k="b", p=flat(p.exterior.coords[:-1]), h=round(h, 1))
        if m: rec["m"] = round(m, 1)
        if x: rec["x"] = x
        out.append(rec)


parts = [(r, local(g)) for r, g in load("building_part")]
for r, g in load("building"):
    if r["is_underground"]: continue
    ll, g = g, local(g)
    if not clip.contains(g.centroid): continue
    gone = next((i for i, s in sites.items() if s.intersection(g).area > .4 * g.area and not projects[i].get("keeps")), None)
    tower = next((v for (x, y), v in TOWERS.items() if ll.contains(shapely.Point(x, y))), None)
    if tower:
        top, pod, share = tower
        add(g, pod)
        s = math.sqrt(share); add(affinity.scale(g.minimum_rotated_rectangle, s, s), top, pod)
        continue
    mine = [(q, h) for q, h in parts if g.buffer(1).contains(h.centroid) and (q["height"] or q["num_floors"])] if r["has_parts"] else []
    if sum(h.area for _, h in mine) < .7 * g.area: add(g, height(r), x=gone)
    for q, h in mine: add(h, height(q), q["min_height"] or 0, gone)

# 400 Central (completed 2025, 515 ft) is missing from the source, so its massing is approximate
box = lambda w, s, e, n: local(shapely.box(w, s, e, n))
add(box(-82.63985, 27.77045, -82.63858, 27.77103), 26)
add(box(-82.63925, 27.77055, -82.63868, 27.77090), 157, 26)

water = unary_union([local(g).buffer(0) for r, g in load("water")
                     if g.geom_type != "LineString" and r["class"] not in ("swimming_pool", "wastewater", "shoal")]).intersection(clip)
for p in polys(water.simplify(1)):
    if p.area > 100:
        out.append(dict(k="w", p=flat(p.exterior.coords[:-1]), o=[flat(i.coords[:-1]) for i in p.interiors if shapely.Polygon(i).area > 60]))
green = unary_union([local(g).buffer(0) for r, g in load("land_use")
                     if r["class"] in ("park", "grass", "pitch", "garden", "golf_course", "dog_park", "playground", "recreation_ground")
                     and "Polygon" in g.geom_type and not (g.area * KX * KY > 200000 and not name(r))]).intersection(clip).difference(water)
for p in polys(green.simplify(1)):
    if p.area > 150: out.append(dict(k="g", p=flat(p.exterior.coords[:-1])))

WIDTH = dict(motorway=11, primary=13, secondary=12, tertiary=10, residential=8, unclassified=8, living_street=7, pedestrian=5, cycleway=3)
streets = {}
for r, g in load("segment"):
    if r["class"] not in WIDTH or r["subtype"] != "road": continue
    for l in lines(local(g).intersection(clip)):
        if l.length < 1: continue
        out.append(dict(k="r", p=flat(l.simplify(.6).coords), c=WIDTH[r["class"]]))
        streets.setdefault(name(r), []).append(l)
AT = {  # street name -> where along the grid to letter it (lon, lat)
    "Central Avenue": [(-82.6437, 27.7711), (-82.6340, 27.7711), (-82.6555, 27.7711)], "Beach Drive Northeast": [(-82.6323, 27.7760)],
    "1st Avenue North": [(-82.6437, 27.7720)], "1st Avenue South": [(-82.6437, 27.7703), (-82.6525, 27.7702)],
    "4th Street North": [(-82.6385, 27.7785)], "4th Street South": [(-82.6385, 27.7650)],
    "2nd Avenue South": [(-82.6437, 27.7694)], "3rd Avenue South": [(-82.6437, 27.7685)], "5th Avenue North": [(-82.6437, 27.7776)],
    "Doctor Martin Luther King Junior Street South": [(-82.6466, 27.7680)], "16th Street South": [(-82.6548, 27.7680)],
    "8th Street South": [(-82.6448, 27.7677)], "1st Street South": [(-82.6340, 27.7660)],
}
for t, spots in AT.items():
    for spot in spots:
        p = local(shapely.Point(spot)); ls = streets.get(t)
        if not ls: print("no street", t); continue
        l = min(ls, key=p.distance); d = l.project(p); q = l.interpolate(d)
        a, b = l.interpolate(max(0, d - 15)), l.interpolate(min(l.length, d + 15))
        ang = math.atan2(b.y - a.y, b.x - a.x)
        if ang > math.pi / 2 + .1: ang -= math.pi
        if ang <= -math.pi / 2 + .1: ang += math.pi
        short = t.replace("Doctor Martin Luther King Junior Street South", "MLK St").replace("Avenue", "Ave").replace("Street", "St").replace("Drive Northeast", "Dr").replace("North", "N").replace("South", "S").replace("Central Ave", "Central Avenue")
        out.append(dict(k="n", t=short, p=flat([(q.x, q.y)]), a=round(ang, 3)))

with open(os.path.join(HERE, "scene.json"), "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(o, separators=(",", ":")) for o in out) + "\n]\n")
from collections import Counter
print(Counter(o["k"] for o in out), "replaced:", Counter(o["x"] for o in out if "x" in o), os.path.getsize(os.path.join(HERE, "scene.json")) // 1024, "KB")
