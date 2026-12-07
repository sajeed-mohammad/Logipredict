from pathlib import Path
import sys
from io import BytesIO
import pandas as pd
import plotly.express as px
from sklearn.metrics import precision_recall_curve, roc_curve
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from model_utils import (FEATURES, load_dataset, get_model_bundle, score_records,
                         recommendation_list)

st.set_page_config(page_title="LogiPredict | Control Tower", page_icon="🚚", layout="wide", initial_sidebar_state="expanded")

# ---------- Dark enterprise styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#080d18; --panel:#111a2b; --panel2:#0d1524; --line:#233149; --muted:#8fa0b8; --text:#edf3ff; --cyan:#39c6e8; --blue:#648cff; }
.stApp { background: radial-gradient(circle at 80% -10%, #172b4b 0, #080d18 42%); color:var(--text); font-family:'DM Sans',sans-serif; }
[data-testid="stSidebar"] { background:#0b1322; border-right:1px solid #1d2a40; }
[data-testid="stSidebar"] * { color:#dce7f8; }
.block-container { padding-top:1.7rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.4px; }
.hero { padding:22px 26px; border:1px solid #263955; border-radius:18px; background:linear-gradient(115deg,rgba(24,45,75,.96),rgba(14,24,42,.92)); margin-bottom:20px; }
.eyebrow { color:#65d7ee; text-transform:uppercase; letter-spacing:2px; font-size:11px; font-weight:700; }
.hero-title { font-family:'Space Grotesk'; font-size:31px; font-weight:700; color:#f3f7ff; margin:4px 0; }
.hero-sub { color:#a8bad3; font-size:14px; }
.metric-card { background:linear-gradient(145deg,#142139,#0f1929); border:1px solid #263751; border-radius:15px; padding:17px 18px; min-height:112px; }
.metric-label { color:#93a6c0; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.8px; }
.metric-value { color:#f1f6ff; font-family:'Space Grotesk'; font-size:29px; font-weight:700; margin-top:7px; }
.metric-foot { color:#7287a5; font-size:11px; margin-top:2px; }
.section-head { color:#eaf2ff; font-family:'Space Grotesk'; font-size:19px; font-weight:600; margin:15px 0 10px; }
.info-card { background:#111b2c; border:1px solid #263751; border-radius:14px; padding:16px; }
div[data-testid="stMetric"] { background:#111b2c; border:1px solid #263751; padding:14px 16px; border-radius:14px; }
.stButton>button { background:linear-gradient(90deg,#287bd8,#36b8d5); color:white; border:0; border-radius:9px; font-weight:700; min-height:43px; }
.stButton>button:hover { border:1px solid #72d9f0; color:white; }
.stDownloadButton>button { border-radius:9px; }
[data-testid="stDataFrame"] { border:1px solid #263751; border-radius:12px; }
small,.muted { color:#91a3bd; }
hr { border-color:#263751; }
</style>
""", unsafe_allow_html=True)



@st.cache_data(show_spinner=False)
def get_data():
    return load_dataset(cleaned=True)

@st.cache_data(show_spinner=False)
def get_raw_data():
    return load_dataset(cleaned=False)

def to_excel_bytes(frame, sheet_name="Data"):
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return buffer.getvalue()

@st.cache_resource(show_spinner="Training the Random Forest model on the project dataset...")
def get_bundle():
    return get_model_bundle()

df = get_data()
bundle = get_bundle()
model = bundle["pipeline"]
metrics = bundle["metrics"]
scored = score_records(model, df, probabilities=bundle["oof_probabilities"])
raw_df = get_raw_data()

# Sidebar navigation
with st.sidebar:
    st.markdown("<div style='font-family:Space Grotesk;font-size:23px;font-weight:700'>🚚 Logi<span style='color:#39c6e8'>Predict</span></div><div style='color:#8295b2;font-size:11px;letter-spacing:1.5px'>DELIVERY INTELLIGENCE</div>", unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("WORKSPACE", ["Overview", "Predict Delivery", "Risk Monitor", "Insights & Analytics", "Model Performance", "Data Explorer"], label_visibility="visible")
    st.markdown("---")
    st.caption("MODEL: Random Forest Classifier")
    st.caption(f"DATASET: {len(df):,} records")
    st.caption("Educational / synthetic dataset")

# Header
st.markdown(f"<div class='hero'><div class='eyebrow'>LOGISTICS CONTROL TOWER  /  {page.upper()}</div><div class='hero-title'>Delivery Performance Intelligence</div><div class='hero-sub'>Monitor delivery operations, estimate delay risk and turn model insights into operational actions.</div></div>", unsafe_allow_html=True)

# Helpers
def metric_card(label, value, foot):
    st.markdown(f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-foot'>{foot}</div></div>", unsafe_allow_html=True)

def style_fig(fig, height=330):
    fig.update_layout(height=height, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(color='#cbd7e8', family='DM Sans'), margin=dict(l=10,r=10,t=35,b=10),
                      legend=dict(bgcolor='rgba(0,0,0,0)'))
    fig.update_xaxes(gridcolor='#233149', zerolinecolor='#233149')
    fig.update_yaxes(gridcolor='#233149', zerolinecolor='#233149')
    return fig

if page == "Overview":
    total=len(df); delayed=int(df.Delivery_Delay.sum()); ontime=total-delayed
    delay_rate=100*delayed/total if total else 0
    high=int((scored.Risk_Level=='High Risk').sum())
    high_pct=100*high/total if total else 0
    c=st.columns(4)
    with c[0]: metric_card("Total deliveries",f"{total:,}","Records in cleaned dataset")
    with c[1]: metric_card("On-time deliveries",f"{ontime:,}",f"{100-delay_rate:.1f}% of historical deliveries")
    with c[2]: metric_card("Delayed deliveries",f"{delayed:,}",f"{delay_rate:.1f}% historical delay rate")
    with c[3]: metric_card("High-risk records",f"{high:,}",f"{high_pct:.1f}% · out-of-fold model scores")
    st.markdown("<div class='section-head'>Operational overview</div>",unsafe_allow_html=True)
    a,b=st.columns([1.05,1])
    with a:
        counts=pd.DataFrame({'Delivery status':['On time','Delayed'],'Records':[ontime,delayed]})
        fig=px.pie(counts,names='Delivery status',values='Records',hole=.68,color='Delivery status',color_discrete_map={'On time':'#36c7a5','Delayed':'#ff6b78'})
        fig.update_traces(textinfo='label+percent',textfont_size=12)
        st.plotly_chart(style_fig(fig,340),use_container_width=True)
    with b:
        bytraffic=(df.groupby('Traffic_Level',as_index=False).Delivery_Delay.mean())
        bytraffic['Delay rate (%)']=bytraffic.Delivery_Delay*100
        fig=px.bar(bytraffic,x='Traffic_Level',y='Delay rate (%)',color='Traffic_Level',color_discrete_sequence=['#39c6e8','#648cff','#a78bfa'],text_auto='.1f')
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig,340),use_container_width=True)
    st.markdown("<div class='section-head'>Highest-risk deliveries (model-scored)</div>",unsafe_allow_html=True)
    cols=['Order_ID','Warehouse','Customer_Location','Traffic_Level','Weather_Condition','Delay_Probability','Risk_Level']
    view=scored.sort_values('Delay_Probability',ascending=False)[cols].head(8).copy()
    view['Delay_Probability']=(view.Delay_Probability*100).round(1).astype(str)+'%'
    st.dataframe(view,use_container_width=True,hide_index=True)
    st.info("Traffic conditions show different historical delay rates in this synthetic sample. Treat these as associations in the dataset, not proof of causation.")
    st.caption("Historical risk scores use 5-fold out-of-fold predictions: each record is scored by a model that did not train on that record. Risk thresholds: High ≥ 80%; Medium ≥ 60%; Low < 60%.")

elif page == "Predict Delivery":
    st.markdown("<div class='section-head'>New shipment risk assessment</div>",unsafe_allow_html=True)
    st.write("Enter the operational details below. The existing Random Forest pipeline estimates the probability that this shipment will be delayed.")
    with st.form("prediction_form"):
        c1,c2,c3=st.columns(3)
        warehouses=sorted(df.Warehouse.dropna().unique().tolist())
        locations=sorted(df.Customer_Location.dropna().unique().tolist())
        modes=sorted(df.Transportation_Mode.dropna().unique().tolist())
        priorities=sorted(df.Delivery_Priority.dropna().unique().tolist())
        weathers=sorted(df.Weather_Condition.dropna().unique().tolist())
        traffics=sorted(df.Traffic_Level.dropna().unique().tolist())
        with c1:
            warehouse=st.selectbox("Warehouse",warehouses)
            location=st.selectbox("Customer location",locations)
            distance=st.number_input("Delivery distance (km)",min_value=0.1,max_value=5000.0,value=35.0,step=1.0)
            mode=st.selectbox("Transportation mode",modes)
        with c2:
            weight=st.number_input("Package weight (kg)",min_value=0.1,max_value=1000.0,value=12.0,step=0.5)
            priority=st.selectbox("Delivery priority",priorities)
            weather=st.selectbox("Weather condition",weathers)
            traffic=st.selectbox("Traffic level",traffics)
        with c3:
            processing=st.number_input("Warehouse processing time (min)",min_value=0.0,max_value=1000.0,value=25.0,step=1.0)
            planned=st.number_input("Planned delivery time (hr)",min_value=0.1,max_value=500.0,value=2.5,step=0.1)
            st.markdown("<div class='info-card'><b>Model</b><br><span class='muted'>Random Forest · 300 trees<br>Same feature set as the training pipeline</span></div>",unsafe_allow_html=True)
        submitted=st.form_submit_button("Predict delivery delay risk",use_container_width=True)
    if submitted:
        record=pd.DataFrame([{'Warehouse':warehouse,'Customer_Location':location,'Delivery_Distance_km':distance,'Transportation_Mode':mode,'Package_Weight_kg':weight,'Delivery_Priority':priority,'Weather_Condition':weather,'Traffic_Level':traffic,'Warehouse_Processing_Time_min':processing,'Planned_Delivery_Time_hr':planned}])[FEATURES]
        prob=float(model.predict_proba(record)[0,1])
        risk,actions=recommendation_list(prob,traffic,weather,processing,distance,priority)
        st.markdown("---")
        x,y,z=st.columns(3)
        with x: metric_card("Predicted delay probability",f"{prob*100:.1f}%","Random Forest output")
        with y: metric_card("Risk category",risk,"Project decision thresholds")
        with z: metric_card("Model prediction","Delayed" if int(model.predict(record)[0])==1 else "On time","Classification at model threshold")
        st.markdown("<div class='section-head'>Recommended operational actions</div>",unsafe_allow_html=True)
        if risk == "High Risk":
            st.error("High delay risk detected. Prioritize operational review before dispatch.")
        elif risk == "Medium Risk":
            st.warning("Elevated delay risk. Increase monitoring and prepare a contingency plan.")
        else:
            st.success("Low predicted delay risk. Continue standard monitoring.")
        for item in actions: st.markdown(f"- {item}")
        st.caption("Recommendations are rule-based operational prompts using the supplied shipment conditions; they are not causal explanations. The probability is a model estimate, not a guaranteed outcome. Dataset is synthetic and intended for educational/portfolio demonstration.")

elif page == "Risk Monitor":
    st.markdown("<div class='section-head'>Shipment risk monitoring</div>",unsafe_allow_html=True)
    f1,f2,f3=st.columns(3)
    with f1: risk_filter=st.multiselect("Risk level",['High Risk','Medium Risk','Low Risk'],default=['High Risk','Medium Risk','Low Risk'])
    with f2: wh_filter=st.multiselect("Warehouse",sorted(scored.Warehouse.unique()),default=sorted(scored.Warehouse.unique()))
    with f3: traffic_filter=st.multiselect("Traffic",sorted(scored.Traffic_Level.unique()),default=sorted(scored.Traffic_Level.unique()))
    filtered=scored[scored.Risk_Level.isin(risk_filter)&scored.Warehouse.isin(wh_filter)&scored.Traffic_Level.isin(traffic_filter)].copy()
    filtered=filtered.sort_values('Delay_Probability',ascending=False)
    k=st.columns(3)
    for col,label in zip(k,['High Risk','Medium Risk','Low Risk']):
        with col: metric_card(label,f"{(filtered.Risk_Level==label).sum():,}","Filtered shipments")
    display_cols=['Order_ID','Warehouse','Customer_Location','Delivery_Distance_km','Transportation_Mode','Weather_Condition','Traffic_Level','Warehouse_Processing_Time_min','Delay_Probability','Risk_Level','Recommended_Action']
    shown=filtered[display_cols].copy(); shown['Delay_Probability']=(shown.Delay_Probability*100).round(1)
    st.dataframe(shown,use_container_width=True,hide_index=True)
    d1,d2=st.columns(2)
    with d1: st.download_button("Download filtered risk report (CSV)",filtered.to_csv(index=False).encode('utf-8'),"logistics_risk_report.csv","text/csv",use_container_width=True)
    with d2: st.download_button("Download filtered risk report (Excel)",to_excel_bytes(filtered,"Risk Report"),"logistics_risk_report.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
    st.caption("Historical risk estimates use out-of-fold probabilities, reducing the optimistic bias that occurs when a model scores records it trained on.")

elif page == "Insights & Analytics":
    st.markdown("<div class='section-head'>What operational factors are associated with delays?</div>",unsafe_allow_html=True)
    c1,c2=st.columns(2)
    for col,field,title in [(c1,'Weather_Condition','Delay rate by weather'),(c2,'Transportation_Mode','Delay rate by transport mode')]:
        grp=df.groupby(field,as_index=False).Delivery_Delay.mean(); grp['Delay rate (%)']=grp.Delivery_Delay*100
        fig=px.bar(grp,x=field,y='Delay rate (%)',color=field,color_discrete_sequence=['#39c6e8','#648cff','#a78bfa','#36c7a5','#ffad66'],title=title,text_auto='.1f'); fig.update_layout(showlegend=False)
        col.plotly_chart(style_fig(fig,330),use_container_width=True)
    c3,c4=st.columns(2)
    with c3:
        grp=df.groupby('Warehouse',as_index=False).Delivery_Delay.mean(); grp['Delay rate (%)']=grp.Delivery_Delay*100
        fig=px.bar(grp,x='Warehouse',y='Delay rate (%)',color='Delay rate (%)',color_continuous_scale=['#36c7a5','#39c6e8','#ff6b78'],title='Delay rate by warehouse',text_auto='.1f')
        st.plotly_chart(style_fig(fig,330),use_container_width=True)
    with c4:
        fig=px.scatter(df,x='Delivery_Distance_km',y='Actual_Delivery_Time_hr',color=df.Delivery_Delay.map({0:'On time',1:'Delayed'}),size='Package_Weight_kg',hover_data=['Order_ID','Warehouse'],title='Distance vs actual delivery time',color_discrete_map={'On time':'#36c7a5','Delayed':'#ff6b78'})
        st.plotly_chart(style_fig(fig,330),use_container_width=True)
    st.markdown("<div class='section-head'>Project rule-based recommendations</div>",unsafe_allow_html=True)
    st.markdown("- **Delay probability ≥ 0.80:** Priority intervention; review route, ETA and dispatch resources.\n- **Delay probability ≥ 0.60 and < 0.80:** Monitor closely and consider a delivery-time buffer.\n- **Below 0.60:** Standard monitoring.\n- **High traffic:** Use traffic-aware alternate routing.\n- **Rain or Storm:** Add a weather-related time buffer.\n- **Warehouse processing time > 45 minutes:** Review warehouse processing bottleneck.")

elif page == "Model Performance":
    st.markdown("<div class='section-head'>Model evaluation and validation</div>",unsafe_allow_html=True)
    st.caption("Primary metrics are measured on a stratified, held-out 20% test set. Model comparison uses 5-fold cross-validation on the training split.")
    c=st.columns(4)
    metric_keys=[("precision","Precision"),("recall","Recall"),("f1","F1 score"),("roc_auc","ROC-AUC")]
    for col,(key,label) in zip(c,metric_keys):
        with col: metric_card(label,f"{metrics[key]:.3f}","Held-out test set")
    c=st.columns(3)
    with c[0]: metric_card("Accuracy",f"{metrics['accuracy']*100:.1f}%","Held-out test set")
    with c[1]: metric_card("Balanced accuracy",f"{metrics['balanced_accuracy']:.3f}","Accounts for both classes")
    with c[2]: metric_card("PR-AUC",f"{metrics['pr_auc']:.3f}","Useful with class imbalance")
    st.markdown("<div class='section-head'>Candidate model comparison · 5-fold CV</div>",unsafe_allow_html=True)
    comparison=bundle['comparison'].copy()
    st.dataframe(comparison.style.format({c:'{:.3f}' for c in comparison.select_dtypes(include='number').columns}),use_container_width=True,hide_index=True)
    fig=px.bar(comparison,x='Model',y='CV F1',color='Model',text_auto='.3f',title='Cross-validated F1 comparison')
    st.plotly_chart(style_fig(fig,330),use_container_width=True)
    a,b=st.columns(2)
    with a:
        cm=bundle['confusion_matrix']
        fig=px.imshow(cm,text_auto=True,x=['Predicted on time','Predicted delayed'],y=['Actual on time','Actual delayed'],color_continuous_scale='Blues',title='Confusion matrix · held-out test set')
        st.plotly_chart(style_fig(fig,360),use_container_width=True)
    with b:
        fi=bundle['feature_importance'].head(12).sort_values('Importance')
        fig=px.bar(fi,x='Importance',y='Feature',orientation='h',title='Permutation importance · held-out test set',color='Importance',color_continuous_scale='Teal')
        st.plotly_chart(style_fig(fig,360),use_container_width=True)
    st.markdown("<div class='section-head'>Classification report</div>",unsafe_allow_html=True)
    report=pd.DataFrame(bundle['metrics']['classification_report']).T
    st.dataframe(report.style.format('{:.3f}'),use_container_width=True)
    st.markdown("<div class='section-head'>Threshold-independent diagnostic curves</div>",unsafe_allow_html=True)
    y_true=bundle['test_targets']
    y_score=bundle['test_probabilities']
    pr_precision,pr_recall,pr_thresholds=precision_recall_curve(y_true,y_score)
    fpr,tpr,roc_thresholds=roc_curve(y_true,y_score)
    a,b=st.columns(2)
    with a:
        pr_fig=px.area(x=pr_recall,y=pr_precision,labels={"x":"Recall","y":"Precision"},title="Precision–Recall curve · held-out test set")
        st.plotly_chart(style_fig(pr_fig,320),use_container_width=True)
    with b:
        roc_fig=px.line(x=fpr,y=tpr,labels={"x":"False positive rate","y":"True positive rate"},title=f"ROC curve · AUC {metrics['roc_auc']:.3f}")
        roc_fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line=dict(dash="dash",color="#8295b2"))
        st.plotly_chart(style_fig(roc_fig,320),use_container_width=True)
    st.caption("Permutation importance measures the change in held-out F1 when a feature is shuffled. It indicates model reliance, not causation. Model comparison is exploratory; the Random Forest remains the deployed prediction model.")

elif page == "Data Explorer":
    st.markdown("<div class='section-head'>Dataset explorer and downloads</div>",unsafe_allow_html=True)
    st.write("Inspect the source and cleaned datasets, search records, apply filters and export the complete or filtered data.")
    dataset_choice=st.radio("Dataset",["Cleaned dataset","Raw dataset"],horizontal=True)
    selected_df=df.copy() if dataset_choice=="Cleaned dataset" else raw_df.copy()
    st.caption(f"{selected_df.shape[0]:,} records · {selected_df.shape[1]} columns")
    q=st.text_input("Search order ID",key="dataset_search")
    f1,f2=st.columns(2)
    with f1: warehouse_filter=st.multiselect("Warehouse filter",sorted(selected_df.Warehouse.dropna().unique()),key="dataset_warehouse")
    with f2: traffic_filter=st.multiselect("Traffic filter",sorted(selected_df.Traffic_Level.dropna().unique()),key="dataset_traffic")
    subset=selected_df.copy()
    if q: subset=subset[subset.Order_ID.astype(str).str.contains(q,case=False,na=False)]
    if warehouse_filter: subset=subset[subset.Warehouse.isin(warehouse_filter)]
    if traffic_filter: subset=subset[subset.Traffic_Level.isin(traffic_filter)]
    st.write(f"Showing **{len(subset):,}** of {len(selected_df):,} records")
    st.dataframe(subset,use_container_width=True,hide_index=True)
    d1,d2,d3,d4=st.columns(4)
    with d1: st.download_button("Download complete CSV",selected_df.to_csv(index=False).encode('utf-8'),"logistics_"+("cleaned" if dataset_choice.startswith("Cleaned") else "raw")+"_dataset.csv","text/csv",use_container_width=True)
    with d2: st.download_button("Download complete Excel",to_excel_bytes(selected_df,"Dataset"),"logistics_"+("cleaned" if dataset_choice.startswith("Cleaned") else "raw")+"_dataset.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
    with d3: st.download_button("Download filtered CSV",subset.to_csv(index=False).encode('utf-8'),"logistics_filtered_dataset.csv","text/csv",use_container_width=True)
    with d4: st.download_button("Download filtered Excel",to_excel_bytes(subset,"Filtered Data"),"logistics_filtered_dataset.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
    st.markdown("<div class='section-head'>Dataset quality snapshot · cleaned data</div>",unsafe_allow_html=True)
    a,b,c=st.columns(3)
    with a: metric_card("Missing values",str(int(df.isna().sum().sum())),"Across all columns")
    with b: metric_card("Duplicate rows",str(int(df.duplicated().sum())),"Exact duplicate records")
    with c: metric_card("Dataset columns",str(df.shape[1]),"Available fields")
    st.info("The included dataset is synthetic and intended for learning and portfolio demonstration. Do not interpret it as live customer or logistics data.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#70839f;font-size:11px'>LOGIPREDICT · Logistics Delivery Performance & Delay Prediction · Random Forest ML</div>",unsafe_allow_html=True)
