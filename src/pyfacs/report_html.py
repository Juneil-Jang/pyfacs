"""Self-contained report. All study-supplied text is escaped."""
from base64 import b64encode
from html import escape


STYLE = """
*{box-sizing:border-box}body{margin:auto;background:#f0f4f6;color:#17334a;font:15px/1.55 system-ui}
main{max-width:1140px;padding:24px;margin:auto}header{background:#123149;color:white;padding:32px}
header small{color:#9ce4d2;letter-spacing:2px;font-weight:700}h1{font-size:32px;margin:8px 0}
h2{font-size:21px;margin:0 0 12px}section{background:white;margin:18px 0;padding:24px;border-radius:8px}
p{max-width:88ch}.note{padding:12px 15px;border-left:4px solid #dc8339;background:#fff6e9}
div{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:7px 10px;border-bottom:1px solid #dce6ed;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{background:#ecf5f4;color:#13665c}
img{width:100%;height:auto;margin-top:16px}summary{cursor:pointer;color:#126d65;font-weight:600;margin:12px 0}
@media print{body{background:white}main{padding:0}section{break-inside:avoid}table{font-size:9px}}
"""


def table(df):
    return "<div>" + df.to_html(index=False, border=0, escape=True, na_rep="—",
                                float_format=lambda n: f"{n:.4f}") + "</div>"


def report_html(t, s, focus, left, right, cluster, decision, figures, flow):
    def image(name):
        if name not in figures:
            return ""
        data = b64encode(figures[name].read_bytes()).decode()
        return f'<img alt="{name}" src="data:image/png;base64,{data}">'

    a, b, c = map(escape, (left, right, str(cluster)))
    choice = escape(decision["selected"] or "No run selected")
    why = escape(decision["rationale"])
    selected = focus["tracking"]
    best = selected.sort_values(["Run","Jaccard"], ascending=[True,False]).drop_duplicates("Run")
    overview = t["overview"][["Run","Events","Donors","References","Mode","Cofactor","Applied",
                              "Seed","Resolution","Clusters"]]
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport"
    content="width=device-width, initial-scale=1"><title>PyFACS · Validation report</title>
    <style>{STYLE}</style><main><header><small>PYFACS / ANALYSIS REVIEW</small>
    <h1>Population stability and batch effects</h1>
    {len(overview)} runs · Focus on {a} → {b} · {a} cluster {c}</header>
    <section><h2>01　Experiment and study design</h2>{table(overview)}
    <p>Cell matches require the same original file hashes and within-file event indices.
    Fast runs use the intersection. Donor summaries exclude references and separate repeated samples.</p>
    {table(t['donor_status'])}</section>
    <section><h2>02　Cluster correspondence</h2>{table(t['global'].drop(columns='SharedMarkers'))}
    <p>Values closer to 1 indicate greater agreement. Cluster numbers are local to each run.
    The diagrams below use the same matched events. Hover over a ribbon for its count.</p>
    {flow}{image('Cluster_overlap')}{image('Common_embedding')}
    <p>Preserved requires both inclusion fractions ≥ 80%. Split and merge flags use a 20% share.
    All edges and ties remain in the exported tables.</p></section>"""
    if s:
        trials = s["runs"]
        axis = s["pairs"].groupby("Axis").ARI.agg(["size","min","median","max"]).reset_index()
        html += f"""<section><h2>03　Cofactor and clustering sensitivity</h2>
        <p>{len(trials)} settings including donor exclusions. One parameter varies in each comparison.
        The table summarizes adjusted Rand indices within each axis.</p>
        {table(axis)}{image("Cofactor_sensitivity")}
        <details><summary>Marker transformation by cofactor</summary>{image("Marker_transformation")}</details>
        <details><summary>Cluster stability across seeds</summary>
        <p>Each cluster at seed 42 is compared with its best Jaccard match at four other seeds.
        High ≥ 0.8, moderate ≥ 0.6, low &lt; 0.6. These bands are exploratory.</p>
        {table(s["seed_stability"])}</details></section>"""
    else:
        html += "<section><h2>03　Sensitivity</h2>Parameter sweep not supplied.</section>"
    html += f"""<section><h2>04　Donor contributions</h2>{image('Donor_frequency')}
    <p>Frequencies use analyzed cells within a donor. Contributions use all study cells in a cluster.
    Group contrasts use one row per donor with additive batch adjustment, when estimable.
    Grey cells indicate unavailable estimates. See exported tables for the group order and individual values.</p>
    {image('Donor_influence')}</section>
    <section><h2>05　Batch assessment</h2>
    <p>Same-batch neighbour fractions use up to 6,000 events. Read them alongside random mixing.
    Harmony changes PCs only. A dash represents an unavailable measurement.</p>"""
    if "mixing" in s:
        html += table(s["mixing"])
    else:
        html += table(t["overview"].filter(items=["Run","Pre","Post","RandomMixing","Cells","K"]))
    if "marker_qc" in s:
        qc = s["marker_qc"]
        html += "<details><summary>Fixed membership · all markers</summary>"
        html += table(qc[qc.Population == "All"]) + "</details>"
    html += f"""</section><section><h2>06　Selected population · {a} / {c}</h2>
    <p>Best overlap by Jaccard in each run. Retention measures recovery of the original events.
    Purity measures their fraction in the target cluster. Both denominators use matched events.</p>
    {table(best)}{image('Selected_events')}
    <details><summary>Donor and sample composition</summary>{table(focus['composition'])}</details>"""
    if "sweep_tracking" in focus:
        html += "<details><summary>Best overlap in each sensitivity run</summary>"
        html += table(focus["sweep_tracking"]) + "</details>"
    if "raw_quantiles" in focus:
        html += "<details><summary>Original marker distributions</summary>"+table(focus["raw_quantiles"])+"</details>"
    html += f"""</section><section><h2>07　Decision and limitations</h2>
    <strong>{choice}</strong><p>{why}</p>
    <p class="note">Agreement and mixing cannot establish cell identity or biological preservation.
    Donor contrasts are descriptive. No significance tests or automatic ranking were applied.
    This local report includes potentially sensitive sample identifiers.</p></section></main></html>"""
    return html
