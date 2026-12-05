import os, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent      # all files are read from / written to the folder containing this script

def find_raw():
    """Locate the raw order file next to this script (accepts underscores or spaces in the name)."""
    for name in ("Nassau_Candy_Distributor.csv", "Nassau Candy Distributor.csv"):
        if (HERE / name).exists(): return HERE / name
    for p in HERE.glob("*.csv"):
        if "distributor" in p.name.lower() and "clean" not in p.name.lower(): return p
    sys.exit(f"Raw data file not found.\nPut the original order file (e.g. 'Nassau_Candy_Distributor.csv') in:\n  {HERE}\n"
             f"CSV files currently there: {[p.name for p in HERE.glob('*.csv')] or 'none'}")

RAW = find_raw()
FACTORY_MAP = HERE / "factories.csv"
if not FACTORY_MAP.exists(): sys.exit(f"factories.csv not found in:\n  {HERE}")
REPAIR_DATES = True    # see Section 2: Ship Date offsets are corrupt in the raw file
DELAY_THRESHOLD = 5    # days; shipment is "delayed" if lead time > threshold
MIN_ROUTE_N = 20       # minimum shipments for a route to be ranked
SAVE_FIGURES = True    # needs matplotlib + seaborn
CLEAN_OUT = HERE / "Nassau_Clean_Data.csv"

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
df["State/Province"] = df["State/Province"].str.title().replace({"Washington Dc":"District of Columbia","District Of Columbia":"District of Columbia"})
df["City"] = df["City"].str.title()
df["Region"] = df["Region"].str.title()
df["Postal Code"] = df["Postal Code"].astype(str).str.replace(r"\.0$","",regex=True).str.zfill(5)
df["Country"] = df["Country/Region"].replace({"United States":"US","Canada":"CA"})
df["State Code"] = df["State/Province"].map(lambda s: US.get(s, (None,))[0])
df["Is US State"] = df["State Code"].notna()
log.append(f"Non-US (Canadian) rows kept in tables, excluded from US map: {(~df['Is US State']).sum()}")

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
    sns.set_theme(style="whitegrid", palette="deep"); P = str(HERE / "figures") + os.sep; os.makedirs(P, exist_ok=True)
    def save(n): plt.tight_layout(); plt.savefig(P+n, dpi=150); plt.close()
    plt.figure(figsize=(7,4)); sns.histplot(df["Lead Time"], bins=range(0,13), discrete=True); plt.title("Distribution of shipping lead time (days)"); save("01_lead_hist.png")
    plt.figure(figsize=(7,4)); sns.boxplot(data=df, x="Ship Mode", y="Lead Time", order=["Same Day","First Class","Second Class","Standard Class"]); plt.title("Lead time by ship mode"); save("02_mode_box.png")
    plt.figure(figsize=(7,4)); sns.barplot(data=regions, x="Region", y="Avg_Lead"); plt.title("Average lead time by region (days)"); save("03_region_bar.png")
    plt.figure(figsize=(7,4)); sns.heatmap(rm.pivot(index="Region", columns="Ship Mode", values="Avg_Lead"), annot=True, fmt=".2f", cmap="YlOrRd"); plt.title("Avg lead time: Region x Ship Mode"); save("04_region_mode_heat.png")
    plt.figure(figsize=(7,4)); sns.barplot(data=fac, x="Factory", y="Avg_Lead"); plt.xticks(rotation=20); plt.title("Average lead time by factory"); save("05_factory_bar.png")
    plt.figure(figsize=(7,5)); s=states[states.Shipments>=10]; sns.scatterplot(data=s, x="Shipments", y="Avg_Lead", size="Delay_Pct", hue="Delay_Pct", palette="rocket_r", sizes=(30,300)); plt.xscale("log"); plt.title("State volume vs lead time (bubble = delay %)"); save("06_state_bubble.png")
    m = df.groupby("Order Month")["Lead Time"].mean(); plt.figure(figsize=(9,3.5)); m.plot(); plt.xticks(rotation=60); plt.title("Monthly average lead time"); save("07_monthly.png")
    print("\nFigures saved to figures/")
