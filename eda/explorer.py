"""Pack the route explorer into one offline HTML file. No remote dependencies."""
import json
from pathlib import Path
from geography import state_rings


def build(df, geo, out):
    rows = df.sort_values(["date","load_id"]).copy()
    rows["date"] = rows.date.dt.strftime("%Y-%m-%d")
    # Keep invalid weights visible on individual trips but omit them from price/lb.
    fields = ["pickup","delivery","date","equipment","posted_rate","distance","weight","usd_mile","usd_lb","load_id"]
    payload = rows[fields].to_json(orient="values",double_precision=9)
    points = geo[["lon","lat","reference_lon","reference_lat"]].to_json(orient="index")
    rings = json.dumps([p.round(4).tolist() for p in state_rings()],separators=(",",":"))
    template = (Path(__file__).parent/"route_template.html").read_text(encoding="utf-8")
    for token,data in [("__LOADS__",payload),("__PLACES__",points),("__SHAPES__",rings)]:
        template = template.replace(token,data.replace("</","<\\/"))
    (out/"route_explorer.html").write_text(template,encoding="utf-8")
