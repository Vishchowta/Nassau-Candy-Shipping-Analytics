"""
Nassau Candy Distributor - Factory-to-Customer Shipping Route Efficiency
clean_eda.py : cleaning + validation + feature engineering + EDA (+ optional Excel 3D dashboard)

Inputs : Nassau_Candy_Distributor.csv (raw), factories.csv (product -> factory mapping)
Output : Nassau_Clean_Data.csv  (what app.py reads)
         figures/*.png          (if SAVE_FIGURES)
         Nassau_Route_Dashboard.xlsx (if BUILD_EXCEL; needs openpyxl)
Run    : python clean_eda.py
"""
import os
import numpy as np, pandas as pd

RAW = "Nassau_Candy_Distributor.csv"
FACTORY_MAP = "factories.csv"
REPAIR_DATES = True    # see Section 2: Ship Date offsets are corrupt in the raw file
DELAY_THRESHOLD = 5    # days; shipment is "delayed" if lead time > threshold
MIN_ROUTE_N = 20       # minimum shipments for a route to be ranked
SAVE_FIGURES = True    # needs matplotlib + seaborn
BUILD_EXCEL = True     # builds the Excel 3D dashboard (needs openpyxl)
CLEAN_OUT = "Nassau_Clean_Data.csv"
EXCEL_OUT = "Nassau_Route_Dashboard.xlsx"

US = {  # state: (abbr, centroid lat, centroid lon)
"Alabama":("AL",32.8,-86.8),"Alaska":("AK",64.2,-149.5),"Arizona":("AZ",34.2,-111.7),"Arkansas":("AR",34.9,-92.4),
"California":("CA",37.2,-119.5),"Colorado":("CO",39.0,-105.5),"Connecticut":("CT",41.6,-72.7),"Delaware":("DE",39.0,-75.5),
"District of Columbia":("DC",38.9,-77.0),"Florida":("FL",28.6,-82.4),"Georgia":("GA",32.7,-83.4),"Hawaii":("HI",20.8,-156.3),
"Idaho":("ID",44.4,-114.6),"Illinois":("IL",40.0,-89.2),"Indiana":("IN",39.9,-86.3),"Iowa":("IA",42.1,-93.5),
"Kansas":("KS",38.5,-98.4),"Kentucky":("KY",37.5,-85.3),"Louisiana":("LA",31.1,-92.0),"Maine":("ME",45.4,-69.2),
"Maryland":("MD",39.0,-76.8),"Massachusetts":("MA",42.3,-71.8),"Michigan":("MI",44.3,-85.4),"Minnesota":("MN",46.3,-94.3),
"Mississippi":("MS",32.7,-89.7),"Missouri":("MO",38.4,-92.5),"Montana":("MT",47.0,-109.6),"Nebraska":("NE",41.5,-99.8),
"Nevada":("NV",39.3,-116.6),"New Hampshire":("NH",43.7,-71.6),"New Jersey":("NJ",40.1,-74.7),"New Mexico":("NM",34.4,-106.1),
"New York":("NY",42.9,-75.5),"North Carolina":("NC",35.6,-79.4),"North Dakota":("ND",47.5,-100.5),"Ohio":("OH",40.3,-82.8),
"Oklahoma":("OK",35.6,-97.5),"Oregon":("OR",43.9,-120.6),"Pennsylvania":("PA",40.9,-77.8),"Rhode Island":("RI",41.7,-71.5),
"South Carolina":("SC",33.9,-80.9),"South Dakota":("SD",44.4,-100.2),"Tennessee":("TN",35.9,-86.4),"Texas":("TX",31.5,-99.3),
"Utah":("UT",39.3,-111.7),"Vermont":("VT",44.1,-72.7),"Virginia":("VA",37.5,-78.8),"Washington":("WA",47.4,-120.5),
"West Virginia":("WV",38.6,-80.6),"Wisconsin":("WI",44.6,-89.9),"Wyoming":("WY",43.0,-107.5)}

def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2-lat1)*p/2)**2 + np.cos(lat1*p)*np.cos(lat2*p)*np.sin((lon2-lon1)*p/2)**2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))   # miles

# ------------------------------------------------------------------ 1. LOAD + VALIDATE
df = pd.read_csv(RAW)
log = [f"Raw rows: {len(df):,}"]
df.columns = [c.strip() for c in df.columns]
for c in [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]:
    df[c] = df[c].astype(str).str.strip()
df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y", errors="coerce")
df["Ship Date"]  = pd.to_datetime(df["Ship Date"],  format="%d-%m-%Y", errors="coerce")
bad_dates = df[["Order Date","Ship Date"]].isna().any(axis=1).sum()
df = df.dropna(subset=["Order Date","Ship Date"])
log.append(f"Rows with unparseable dates removed: {bad_dates}")
n = len(df); df = df.drop_duplicates(); log.append(f"Exact duplicate rows removed: {n-len(df)}")
log.append(f"Missing values remaining: {int(df.isna().sum().sum())}")

# ------------------------------------------------------------------ 2. LEAD TIME (+ date repair)
df["Raw Lead Time"] = (df["Ship Date"] - df["Order Date"]).dt.days
df["Order ID Year"] = df["Order ID"].str.extract(r"^[A-Z]{2}-(\d{4})-")[0].astype(int)
if REPAIR_DATES:
    # Raw lead times are 904-1,642 days. Inside each Order-ID-year cohort they sit in a 11-day band
    # around a constant offset (904 / 1,269 / 1,634 - exactly 365 apart), i.e. Ship Date was shifted
    # by a constant. We subtract each cohort's minimum so the fastest shipment = 0 days (Same Day).
    base = df.groupby("Order ID Year")["Raw Lead Time"].transform("min")
    df["Lead Time"] = df["Raw Lead Time"] - base
    df["Ship Date"] = df["Order Date"] + pd.to_timedelta(df["Lead Time"], unit="D")
    log.append("Date repair applied: cohort baselines " + str(df.assign(b=base).groupby("Order ID Year")["b"].first().to_dict()))
else:
    df["Lead Time"] = df["Raw Lead Time"]
neg = (df["Lead Time"] < 0).sum(); df = df[df["Lead Time"] >= 0]
log.append(f"Negative lead times removed: {neg}")

# ------------------------------------------------------------------ 3. STANDARDISE GEOGRAPHY
df["State/Province"] = df["State/Province"].str.title().replace({"Washington Dc":"District of Columbia"})
df["City"] = df["City"].str.title()
df["Region"] = df["Region"].str.title()
df["Postal Code"] = df["Postal Code"].astype(str).str.replace(r"\.0$","",regex=True).str.zfill(5)
df["Country"] = df["Country/Region"].replace({"United States":"US","Canada":"CA"})
df["State Code"] = df["State/Province"].map(lambda s: US.get(s, (None,))[0])
df["Is US State"] = df["State Code"].notna()
log.append(f"Canadian provinces kept in tables, excluded from US map: {(~df['Is US State']).sum()} rows")

# ------------------------------------------------------------------ 4. FACTORY MAPPING + FEATURES
fm = pd.read_csv(FACTORY_MAP)
df = df.merge(fm, on="Product Name", how="left")
log.append(f"Rows with no factory mapping: {df['Factory'].isna().sum()}")
df["Route (State)"]  = df["Factory"] + " -> " + df["State/Province"]
df["Route (Region)"] = df["Factory"] + " -> " + df["Region"]
cent = {k:(v[1],v[2]) for k,v in US.items()}
df["Dest Lat"] = df["State/Province"].map(lambda s: cent.get(s,(np.nan,np.nan))[0])
df["Dest Lon"] = df["State/Province"].map(lambda s: cent.get(s,(np.nan,np.nan))[1])
df["Distance (mi)"] = haversine(df["Factory Lat"], df["Factory Lon"], df["Dest Lat"], df["Dest Lon"]).round(0)
df["Delayed"] = (df["Lead Time"] > DELAY_THRESHOLD).astype(int)
df["Gross Margin %"] = (df["Gross Profit"]/df["Sales"]*100).round(2)
df["Order Month"] = df["Order Date"].dt.to_period("M").astype(str)
df["Order Year"] = df["Order Date"].dt.year
df = df.drop(columns=["Row ID"]).reset_index(drop=True)
df.insert(0, "Row ID", range(1, len(df)+1))
df.to_csv(CLEAN_OUT, index=False)
log.append(f"Clean rows: {len(df):,}")
print("\n".join(log))

# ------------------------------------------------------------------ 5. AGGREGATION + SCORING
def agg(d, keys):
    g = d.groupby(keys).agg(Shipments=("Lead Time","size"), Avg_Lead=("Lead Time","mean"),
        Std_Lead=("Lead Time","std"), Median_Lead=("Lead Time","median"), Delay_Pct=("Delayed","mean"),
        Sales=("Sales","sum"), Profit=("Gross Profit","sum"), Avg_Miles=("Distance (mi)","mean")).reset_index()
    g["Delay_Pct"] *= 100; g["Std_Lead"] = g["Std_Lead"].fillna(0)
    rng = g["Avg_Lead"].max() - g["Avg_Lead"].min()
    g["Efficiency_Score"] = 100*(g["Avg_Lead"].max()-g["Avg_Lead"])/rng if rng else 100.0
    return g.round(3)

routes = agg(df, ["Factory","State/Province","Region"])
routes = routes[routes.Shipments >= MIN_ROUTE_N].copy()
# re-normalise score inside the ranked set; rank fastest -> slowest (ties: more volume first)
routes["Efficiency_Score"] = (100*(routes.Avg_Lead.max()-routes.Avg_Lead)/(routes.Avg_Lead.max()-routes.Avg_Lead.min())).round(2)
routes = routes.sort_values(["Avg_Lead","Shipments"], ascending=[True,False]).reset_index(drop=True)
routes["Rank"] = routes.index + 1
routes_region = agg(df, ["Factory","Region"]); states = agg(df, ["State/Province","State Code"]); regions = agg(df, ["Region"])
modes = agg(df, ["Ship Mode"]); fac = agg(df, ["Factory"])
modes["Avg_Sales_per_Order"] = df.groupby("Ship Mode")["Sales"].mean().reindex(modes["Ship Mode"]).values.round(2)
modes["Margin_Pct"] = (df.groupby("Ship Mode")["Gross Profit"].sum()/df.groupby("Ship Mode")["Sales"].sum()*100).reindex(modes["Ship Mode"]).values.round(2)
rm = agg(df, ["Region","Ship Mode"])

# mix-adjusted lead: how much of a route's lead time is just ship-mode mix?
exp = df.groupby("Ship Mode")["Lead Time"].transform("mean")
df["Mix Adj Lead"] = df["Lead Time"] - exp
mix = df.groupby(["Factory","State/Province"]).agg(n=("Lead Time","size"), raw=("Lead Time","mean"), adj=("Mix Adj Lead","mean")).query("n>=@MIN_ROUTE_N")
print("\nRoute raw avg lead spread (max-min):", round(mix.raw.max()-mix.raw.min(),2), "days | after removing ship-mode mix:", round(mix.adj.max()-mix.adj.min(),2), "days")
print("Correlation distance vs lead:", round(df[["Distance (mi)","Lead Time"]].corr().iloc[0,1],3))
print("\nBy mode:\n", modes[["Ship Mode","Shipments","Avg_Lead","Std_Lead","Delay_Pct","Avg_Sales_per_Order","Margin_Pct"]].to_string(index=False))
print("\nBy region:\n", regions[["Region","Shipments","Avg_Lead","Delay_Pct"]].to_string(index=False))
print("\nBy factory:\n", fac[["Factory","Shipments","Avg_Lead","Delay_Pct"]].to_string(index=False))
print("\nTop 10:\n", routes.head(10)[["Factory","State/Province","Shipments","Avg_Lead","Std_Lead","Efficiency_Score"]].to_string(index=False))
print("\nBottom 10:\n", routes.tail(10)[["Factory","State/Province","Shipments","Avg_Lead","Std_Lead","Efficiency_Score"]].to_string(index=False))
print("\nTop volume states:\n", states.sort_values("Shipments",ascending=False).head(8)[["State/Province","Shipments","Avg_Lead","Delay_Pct"]].to_string(index=False))
print("\nWorst states (n>=50):\n", states[states.Shipments>=50].sort_values("Avg_Lead",ascending=False).head(8)[["State/Province","Shipments","Avg_Lead","Delay_Pct"]].to_string(index=False))
print("\nRoutes ranked:", len(routes), "| overall avg lead", round(df['Lead Time'].mean(),2), "| delay % @5d", round(df.Delayed.mean()*100,1))

# ------------------------------------------------------------------ 6. EDA FIGURES
if SAVE_FIGURES:
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt, seaborn as sns
    sns.set_theme(style="whitegrid", palette="deep"); P = "figures/"; os.makedirs(P, exist_ok=True)
    def save(n): plt.tight_layout(); plt.savefig(P+n, dpi=150); plt.close()
    plt.figure(figsize=(7,4)); sns.histplot(df["Lead Time"], bins=range(0,13), discrete=True); plt.title("Distribution of shipping lead time (days)"); save("01_lead_hist.png")
    plt.figure(figsize=(7,4)); sns.boxplot(data=df, x="Ship Mode", y="Lead Time", order=["Same Day","First Class","Second Class","Standard Class"]); plt.title("Lead time by ship mode"); save("02_mode_box.png")
    plt.figure(figsize=(7,4)); sns.barplot(data=regions, x="Region", y="Avg_Lead"); plt.title("Average lead time by region (days)"); save("03_region_bar.png")
    plt.figure(figsize=(7,4)); sns.heatmap(rm.pivot(index="Region", columns="Ship Mode", values="Avg_Lead"), annot=True, fmt=".2f", cmap="YlOrRd"); plt.title("Avg lead time: Region x Ship Mode"); save("04_region_mode_heat.png")
    plt.figure(figsize=(7,4)); sns.barplot(data=fac, x="Factory", y="Avg_Lead"); plt.xticks(rotation=20); plt.title("Average lead time by factory"); save("05_factory_bar.png")
    plt.figure(figsize=(7,5)); s=states[states.Shipments>=10]; sns.scatterplot(data=s, x="Shipments", y="Avg_Lead", size="Delay_Pct", hue="Delay_Pct", palette="rocket_r", sizes=(30,300)); plt.xscale("log"); plt.title("State volume vs lead time (bubble = delay %)"); save("06_state_bubble.png")
    m = df.groupby("Order Month")["Lead Time"].mean(); plt.figure(figsize=(9,3.5)); m.plot(); plt.xticks(rotation=60); plt.title("Monthly average lead time"); save("07_monthly.png")
    print("\nFigures saved to figures/")

# ------------------------------------------------------------------ 7. EXCEL 3D DASHBOARD (optional)
def build_excel(df, routes, out):
    """Excel dashboard: KPI tiles, 3D charts, leaderboard, benchmarks. Metrics are live formulas on Clean_Data."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.chart import BarChart3D, PieChart3D, Reference
    from openpyxl.chart.label import DataLabelList
    from openpyxl.chart.shapes import GraphicalProperties
    from openpyxl.formatting.rule import ColorScaleRule, CellIsRule
    from openpyxl.utils import get_column_letter as L
    N = len(df); LAST = N + 1
    NAVY, TEAL, ORANGE, LIGHT = "1F2A44", "16A085", "E67E22", "F4F6FA"
    F = lambda **k: Font(name="Arial", **k)
    hdr_fill = PatternFill("solid", fgColor=NAVY); thin = Side(style="thin", color="D0D5DD")
    wb = Workbook()
    # ---------------- Config
    cfg = wb.active; cfg.title = "Config"
    cfg["A1"] = "Assumptions & Controls"; cfg["A1"].font = F(size=16, bold=True, color=NAVY)
    rows = [("Delay threshold (days) - lead time above this = delayed", 5, "INPUT: change me; every Delay % in the workbook recalculates"),
            ("Bottleneck: minimum state shipments", 100, "INPUT: state is a bottleneck if volume >= this AND avg lead > network average"),
            ("Minimum shipments for a route to be ranked", 20, "Applied when the leaderboard was built (clean_eda.py)")]
    for i,(a,b,c) in enumerate(rows, start=3):
        cfg.cell(i,1,a).font=F(); x=cfg.cell(i,2,b); x.font=F(bold=True,color="0000FF"); x.fill=PatternFill("solid",fgColor="FFFF00"); cfg.cell(i,3,c).font=F(italic=True,color="666666")
    notes = ["DATA NOTES",
     "1. Raw Ship Dates were 904-1,642 days after Order Dates (corrupt). Within each Order-ID-year cohort they form a tight band above a constant offset (904/1,269/1,634 days).",
     "   Each cohort's minimum was subtracted so the fastest shipment = 0 days. Verify against the source system. Order Dates are used as supplied.",
     "2. Factory mapping and factory coordinates come from factories.csv (editable). Distances are great-circle miles from the factory to the destination state centroid.",
     "3. Canadian provinces are kept in tables but excluded from the US map. Gross margin is used as the cost proxy: no shipping cost exists in the dataset.",
     "4. Route Efficiency Score = 100 x (max avg lead - route avg lead) / (max - min) across ranked routes. 100 = fastest, 0 = slowest.",
     "5. Lead-time standard deviation per route was computed in Python (static values); all other metrics are live formulas on the Clean_Data sheet."]
    for i,t in enumerate(notes, start=8): cfg.cell(i,1,t).font=F(bold=(i==8))
    cfg.column_dimensions["A"].width=62; cfg.column_dimensions["B"].width=12; cfg.column_dimensions["C"].width=80

    # ---------------- Clean_Data
    cd = wb.create_sheet("Clean_Data")
    cols = ["Row ID","Order ID","Order Date","Ship Date","Ship Mode","Country","State/Province","State Code","Region","Factory","Route (State)",
            "Product Name","Sales","Units","Gross Profit","Distance (mi)"]
    for j,c in enumerate(cols+["Lead Time","Delayed"], start=1):
        h=cd.cell(1,j,c); h.font=F(bold=True,color="FFFFFF"); h.fill=hdr_fill
    for i,r in enumerate(df[cols].itertuples(index=False), start=2):
        for j,v in enumerate(r, start=1):
            if hasattr(v,"to_pydatetime"): v=v.to_pydatetime()
            if pd.isna(v) if not isinstance(v,str) else False: v=None
            cd.cell(i,j,v)
        cd.cell(i,17,f"=D{i}-C{i}"); cd.cell(i,18,f"=IF(Q{i}>Config!$B$3,1,0)")
    for i in range(2,LAST+1): cd.cell(i,3).number_format=cd.cell(i,4).number_format="yyyy-mm-dd"
    for j,w in enumerate([8,32,12,12,15,8,18,8,10,18,32,32,9,7,11,11,10,8], start=1): cd.column_dimensions[L(j)].width=w
    cd.freeze_panes="A2"; cd.auto_filter.ref=f"A1:R{LAST}"
    R = lambda col: f"Clean_Data!${col}$2:${col}${LAST}"
    LEAD, DEL = R("Q"), R("R")
    cfg["A6"]="Network average lead time (days) - calculated"; cfg["A6"].font=F(); cfg["B6"]=f"=AVERAGE({LEAD})"; cfg["B6"].number_format="0.00"; cfg["B6"].font=F(bold=True); cfg["C6"]="FORMULA: used by the bottleneck rule on State_Summary"; cfg["C6"].font=F(italic=True,color="666666")

    def style_header(ws,row,ncol):
        for j in range(1,ncol+1):
            c=ws.cell(row,j); c.font=F(bold=True,color="FFFFFF"); c.fill=hdr_fill; c.alignment=Alignment(horizontal="center",vertical="center",wrap_text=True)
    def body(ws,r0,r1,ncol,fmts):
        for i in range(r0,r1+1):
            for j in range(1,ncol+1):
                c=ws.cell(i,j); c.font=F(); c.border=Border(bottom=thin)
                if j in fmts: c.number_format=fmts[j]
    def title(ws,t,sub): 
        ws["A1"]=t; ws["A1"].font=F(size=16,bold=True,color=NAVY); ws["A2"]=sub; ws["A2"].font=F(italic=True,color="666666")

    def summary(name, ttl, keycol, keys, extra_cols=()):
        ws=wb.create_sheet(name); title(ws,ttl,"All metrics are live formulas on Clean_Data. Delay % uses Config!B3.")
        heads=["Key","Shipments","Avg Lead Time (days)","Delay %","Total Sales ($)","Gross Profit ($)","Share of Shipments"]+list(extra_cols)
        for j,h in enumerate(heads, start=1): ws.cell(4,j,h)
        style_header(ws,4,len(heads)); ws.row_dimensions[4].height=32
        k=R(keycol); a=5; b=4+len(keys)
        for i,key in enumerate(keys, start=a):
            ws.cell(i,1,key); ws.cell(i,2,f"=COUNTIFS({k},$A{i})"); ws.cell(i,3,f"=IFERROR(AVERAGEIFS({LEAD},{k},$A{i}),0)")
            ws.cell(i,4,f"=IFERROR(SUMIFS({DEL},{k},$A{i})/B{i},0)"); ws.cell(i,5,f"=SUMIFS({R('M')},{k},$A{i})"); ws.cell(i,6,f"=SUMIFS({R('O')},{k},$A{i})")
            ws.cell(i,7,f"=B{i}/SUM($B${a}:$B${b})")
        body(ws,a,b,len(heads),{2:"#,##0",3:"0.00",4:"0.0%",5:"$#,##0",6:"$#,##0",7:"0.0%"})
        ws.column_dimensions["A"].width=26
        for j in range(2,len(heads)+1): ws.column_dimensions[L(j)].width=16
        ws.conditional_formatting.add(f"C{a}:C{b}", ColorScaleRule(start_type="min",start_color="63BE7B",mid_type="percentile",mid_value=50,mid_color="FFEB84",end_type="max",end_color="F8696B"))
        ws.conditional_formatting.add(f"D{a}:D{b}", ColorScaleRule(start_type="min",start_color="FFFFFF",end_type="max",end_color="F8696B"))
        return ws,a,b

    modes = ["Same Day","First Class","Second Class","Standard Class"]
    regions = sorted(df["Region"].unique()); factories = df["Factory"].value_counts().index.tolist()
    states = df["State/Province"].value_counts().index.tolist()
    wsM,ma,mb = summary("ShipMode_Summary","Ship Mode Performance","E",modes,["Avg Sales / Order ($)","Margin %"])
    for i in range(ma,mb+1):
        wsM.cell(i,8,f"=SUMIFS({R('M')},{R('E')},$A{i})/B{i}").number_format="$0.00"; wsM.cell(i,9,f"=F{i}/E{i}").number_format="0.0%"
        for j in (8,9): wsM.cell(i,j).font=F(); wsM.cell(i,j).border=Border(bottom=thin)
    wsR,ra,rb = summary("Region_Summary","Regional Performance","I",regions)
    wsF,fa,fb = summary("Factory_Summary","Factory Performance","J",factories)
    wsS,sa,sb = summary("State_Summary","State Performance & Bottleneck Detection","G",states,["Avg Distance (mi)","Bottleneck?"])
    for i in range(sa,sb+1):
        wsS.cell(i,8,f"=IFERROR(AVERAGEIFS({R('P')},{R('G')},$A{i}),0)").number_format="#,##0"
        wsS.cell(i,9,f'=IF(AND(B{i}>=Config!$B$4,C{i}>Config!$B$6),"BOTTLENECK","")')
        for j in (8,9): wsS.cell(i,j).font=F(); wsS.cell(i,j).border=Border(bottom=thin)
    wsS.conditional_formatting.add(f"I{sa}:I{sb}", CellIsRule(operator="equal",formula=['"BOTTLENECK"'],fill=PatternFill("solid",bgColor="F8CBAD"),font=Font(bold=True,color="C00000")))

    # Region x Mode matrix
    wm=wb.create_sheet("Region_x_Mode"); title(wm,"Average Lead Time: Region x Ship Mode (days)","Live AVERAGEIFS formulas")
    for j,h in enumerate(["Region"]+modes, start=1): wm.cell(4,j,h)
    style_header(wm,4,5)
    for i,rg in enumerate(regions, start=5):
        wm.cell(i,1,rg)
        for j,m in enumerate(modes, start=2): wm.cell(i,j,f'=IFERROR(AVERAGEIFS({LEAD},{R("I")},$A{i},{R("E")},{L(j)}$4),0)')
    body(wm,5,4+len(regions),5,{2:"0.00",3:"0.00",4:"0.00",5:"0.00"}); wm.column_dimensions["A"].width=16
    for j in range(2,6): wm.column_dimensions[L(j)].width=16
    wm.conditional_formatting.add(f"B5:E{4+len(regions)}", ColorScaleRule(start_type="min",start_color="63BE7B",mid_type="percentile",mid_value=50,mid_color="FFEB84",end_type="max",end_color="F8696B"))

    # Route leaderboard
    wl=wb.create_sheet("Route_Leaderboard"); title(wl,"Route Performance Leaderboard (Factory -> Customer State)",f"{len(routes)} routes with >= 20 shipments, sorted fastest to slowest. Std Dev is static (Python); everything else is a live formula.")
    H=["Rank","Factory","Destination State","Region","Route","Shipments","Avg Lead Time (days)","Lead Time Std Dev","Delay %","Efficiency Score (0-100)","Tier"]
    for j,h in enumerate(H, start=1): wl.cell(4,j,h)
    style_header(wl,4,len(H)); wl.row_dimensions[4].height=32
    a=5; b=4+len(routes)
    for i,r in enumerate(routes.itertuples(), start=a):
        wl.cell(i,2,r.Factory); wl.cell(i,3,r._2); wl.cell(i,4,r.Region); wl.cell(i,5,f'=B{i}&" -> "&C{i}')
        crit=f'{R("J")},$B{i},{R("G")},$C{i}'
        wl.cell(i,6,f"=COUNTIFS({crit})"); wl.cell(i,7,f"=AVERAGEIFS({LEAD},{crit})"); wl.cell(i,8,round(r.Std_Lead,3))
        wl.cell(i,9,f"=SUMIFS({DEL},{crit})/F{i}"); wl.cell(i,10,f"=100*(MAX($G${a}:$G${b})-G{i})/(MAX($G${a}:$G${b})-MIN($G${a}:$G${b}))")
        wl.cell(i,1,f"=RANK(G{i},$G${a}:$G${b},1)")
        wl.cell(i,11,f'=IF(J{i}>=67,"Efficient",IF(J{i}>=34,"Average","Slow"))')
    body(wl,a,b,len(H),{6:"#,##0",7:"0.00",8:"0.00",9:"0.0%",10:"0.0"})
    for j,w in enumerate([7,18,20,11,36,11,14,14,10,16,11], start=1): wl.column_dimensions[L(j)].width=w
    wl.freeze_panes="A5"
    wl.conditional_formatting.add(f"G{a}:G{b}", ColorScaleRule(start_type="min",start_color="63BE7B",mid_type="percentile",mid_value=50,mid_color="FFEB84",end_type="max",end_color="F8696B"))
    wl.conditional_formatting.add(f"J{a}:J{b}", ColorScaleRule(start_type="min",start_color="F8696B",mid_type="percentile",mid_value=50,mid_color="FFEB84",end_type="max",end_color="63BE7B"))

    # Benchmarks (top / bottom 10 pulled from leaderboard)
    wbk=wb.create_sheet("Benchmarks"); title(wbk,"Efficiency Benchmarking: Top 10 vs Bottom 10 Routes","Pulled by formula from Route_Leaderboard")
    for blk,(c0,label,rows_) in enumerate([(1,"TOP 10 MOST EFFICIENT",[a+k for k in range(10)]),(7,"BOTTOM 10 LEAST EFFICIENT",[b-k for k in range(10)])]):
        wbk.cell(4,c0,label).font=F(bold=True,color=TEAL if blk==0 else "C0392B")
        for j,h in enumerate(["Rank","Route","Shipments","Avg Lead","Score"], start=c0): wbk.cell(5,j,h)
        for j in range(c0,c0+5):
            c=wbk.cell(5,j); c.font=F(bold=True,color="FFFFFF"); c.fill=hdr_fill; c.alignment=Alignment(horizontal="center")
        for k,src in enumerate(rows_):
            rr=6+k
            for off,col,fmt in [(0,"A","0"),(1,"E",None),(2,"F","#,##0"),(3,"G","0.00"),(4,"J","0.0")]:
                c=wbk.cell(rr,c0+off,f"=Route_Leaderboard!{col}{src}"); c.font=F(); c.border=Border(bottom=thin)
                if fmt: c.number_format=fmt
    for col,w in zip("ABCDEFGHIJK",[7,36,11,10,9,3,7,36,11,10,9]): wbk.column_dimensions[col].width=w

    # ---------------- Dashboard
    ds=wb.create_sheet("Dashboard",0); ds.sheet_view.showGridLines=False
    for col in range(1,27): ds.column_dimensions[L(col)].width=11
    ds.merge_cells("A1:Z2"); ds["A1"]="NASSAU CANDY DISTRIBUTOR  |  Factory-to-Customer Shipping Route Efficiency"
    ds["A1"].font=F(size=22,bold=True,color="FFFFFF"); ds["A1"].fill=hdr_fill; ds["A1"].alignment=Alignment(vertical="center",indent=1)
    for r in (1,2):
        for c in range(1,27): ds.cell(r,c).fill=hdr_fill
    ds.merge_cells("A3:Z3"); ds["A3"]="Live formulas on Clean_Data  |  Change the delay threshold on the Config sheet (B3) and every KPI updates"; ds["A3"].font=F(italic=True,color="666666")
    kp=[("Total Shipments",f"=COUNTA({R('B')})","#,##0",NAVY),("Avg Lead Time (days)",f"=AVERAGE({LEAD})","0.00",TEAL),
        ("Delay Frequency",f"=SUM({DEL})/COUNT({LEAD})","0.0%","C0392B"),("Routes Ranked",f"=COUNTA(Route_Leaderboard!B{a}:B{b})","0",ORANGE),
        ("Best Route (days)",f"=MIN(Route_Leaderboard!G{a}:G{b})","0.00","27AE60"),("Worst Route (days)",f"=MAX(Route_Leaderboard!G{a}:G{b})","0.00","8E44AD")]
    for k,(lab,fm,nf,colr) in enumerate(kp):
        c0=1+k*4+ (0); ds.merge_cells(start_row=4,start_column=c0,end_row=4,end_column=c0+3); ds.merge_cells(start_row=5,start_column=c0,end_row=6,end_column=c0+3)
        t=ds.cell(4,c0,lab); t.font=F(bold=True,color="FFFFFF",size=10); t.fill=PatternFill("solid",fgColor=colr); t.alignment=Alignment(horizontal="center")
        v=ds.cell(5,c0,fm); v.font=F(bold=True,size=22,color=colr); v.number_format=nf; v.alignment=Alignment(horizontal="center",vertical="center")
        for r in (5,6):
            for c in range(c0,c0+4): ds.cell(r,c).fill=PatternFill("solid",fgColor=LIGHT)

    # ---------------- 3D charts
    def style3d(ch, ttl, w=15.5, h=8.5, rot=(15,20)):
        ch.title=ttl; ch.roundedCorners=False; ch.width=w; ch.height=h
        if hasattr(ch,'view3D') and ch.view3D is not None:
            ch.view3D.rotX, ch.view3D.rotY = rot; ch.view3D.rAngAx=False; ch.view3D.perspective=30
        if ch.title is not None and hasattr(ch.title,"overlay"): ch.title.overlay=False
        if ch.legend is not None: ch.legend.overlay=False; ch.legend.position="b"
        return ch
    def bar3d(ws, cat_ref, val_refs, ttl, ytitle, colors, anchor, legend=False, labels=True, horizontal=False, **kw):
        ch=BarChart3D(); ch.type="bar" if horizontal else "col"; ch.grouping="clustered"; ch.shape="box"
        for vr,title_from in val_refs: ch.add_data(vr, titles_from_data=title_from)
        ch.set_categories(cat_ref)
        for s_,c in zip(ch.series, colors): s_.graphicalProperties=GraphicalProperties(solidFill=c)
        style3d(ch,ttl,**kw); ch.y_axis.title=ytitle; ch.y_axis.delete=False; ch.x_axis.delete=False; ch.y_axis.majorGridlines=None
        if not legend: ch.legend=None
        if labels: ch.dataLabels=DataLabelList(); ch.dataLabels.showVal=True; ch.dataLabels.showCatName=False; ch.dataLabels.showSerName=False; ch.dataLabels.showLegendKey=False; ch.dataLabels.numFmt="0.00"
        ds.add_chart(ch, anchor); return ch

    # 1 lead time by ship mode
    bar3d(ds, Reference(wsM,min_col=1,min_row=ma,max_row=mb), [(Reference(wsM,min_col=3,min_row=ma,max_row=mb),False)], "Avg Lead Time by Ship Mode (days)","Days",[TEAL],"A8")
    # 2 shipment share pie
    pc=PieChart3D(); pc.add_data(Reference(wsM,min_col=2,min_row=ma,max_row=mb)); pc.set_categories(Reference(wsM,min_col=1,min_row=ma,max_row=mb))
    style3d(pc,"Shipment Volume by Ship Mode",w=12,h=8.5,rot=(30,0)); pc.dataLabels=DataLabelList(); pc.dataLabels.showPercent=True; pc.dataLabels.showVal=False
    pc.dataLabels.showCatName=False; pc.dataLabels.showSerName=False; pc.dataLabels.showLeaderLines=False; ds.add_chart(pc,"N8")
    # 3 region x mode clustered 3D
    ch=BarChart3D(); ch.type="col"; ch.grouping="clustered"
    ch.add_data(Reference(wm,min_col=2,max_col=5,min_row=4,max_row=4+len(regions)), titles_from_data=True); ch.set_categories(Reference(wm,min_col=1,min_row=5,max_row=4+len(regions)))
    for s_,c in zip(ch.series,["27AE60","F1C40F","E67E22","C0392B"]): s_.graphicalProperties=GraphicalProperties(solidFill=c)
    style3d(ch,"Avg Lead Time: Region x Ship Mode (days)",w=15.5,h=8.5,rot=(20,25)); ch.y_axis.delete=False; ch.x_axis.delete=False; ch.y_axis.title="Days"; ds.add_chart(ch,"A26")
    # 4 factory
    bar3d(ds, Reference(wsF,min_col=1,min_row=fa,max_row=fb), [(Reference(wsF,min_col=3,min_row=fa,max_row=fb),False)], "Avg Lead Time by Factory (days)","Days",[NAVY],"N26",w=12)
    # 5 top 10 / bottom 10 routes (horizontal 3D bars)
    bar3d(wbk, Reference(wbk,min_col=2,min_row=6,max_row=15), [(Reference(wbk,min_col=4,min_row=6,max_row=15),False)], "Top 10 Most Efficient Routes (avg days)","Days",["27AE60"],"A44",horizontal=True,w=15.5,h=10)
    bar3d(wbk, Reference(wbk,min_col=8,min_row=6,max_row=15), [(Reference(wbk,min_col=10,min_row=6,max_row=15),False)], "Bottom 10 Least Efficient Routes (avg days)","Days",["C0392B"],"N44",horizontal=True,w=15.5,h=10)
    # 6 regional delay %, 7 top states by volume
    bar3d(wsR, Reference(wsR,min_col=1,min_row=ra,max_row=rb), [(Reference(wsR,min_col=4,min_row=ra,max_row=rb),False)], "Delay Frequency by Region","% delayed",[ORANGE],"A66",w=15.5,h=8.5).dataLabels.numFmt="0.0%"
    bar3d(wsS, Reference(wsS,min_col=1,min_row=sa,max_row=sa+9), [(Reference(wsS,min_col=2,min_row=sa,max_row=sa+9),False)], "Top 10 States by Shipment Volume","Shipments",[TEAL],"N66",w=15.5,h=8.5).dataLabels.numFmt="#,##0"

    order=["Dashboard","Route_Leaderboard","Benchmarks","State_Summary","Region_Summary","Region_x_Mode","ShipMode_Summary","Factory_Summary","Clean_Data","Config"]
    wb._sheets=[wb[n] for n in order]
    for ws in wb.worksheets: ws.sheet_properties.tabColor = NAVY if ws.title=="Dashboard" else TEAL
    wb.save(out); print("Excel dashboard saved to", out)


if BUILD_EXCEL:
    try:
        build_excel(df, routes, EXCEL_OUT)
    except ImportError:
        print("Skipped Excel dashboard: pip install openpyxl")
