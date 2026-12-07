# LogiPredict — Project Brief

**Problem:** Logistics teams need earlier visibility into delivery-delay risk and a concise way to inspect factors associated with delays.

**Prototype:** A Streamlit control-tower dashboard combining descriptive analysis, a Random Forest delay classifier, historical out-of-fold risk monitoring, and rule-based operational prompts.

**Primary workflow:** Explore historical delivery data → assess model quality → enter a proposed shipment → review predicted delay probability and risk band → inspect operational suggestions.

**Scope boundary:** The project uses a synthetic educational dataset. It is a portfolio prototype and does not connect to live carriers, GPS, warehouse systems, or customer records.

**Evaluation:** Stratified held-out test metrics plus 5-fold candidate comparison; historical risk records use out-of-fold scores to avoid in-sample evaluation bias.

**Future real-world requirements:** representative operational data, temporal validation, probability calibration, fairness/subgroup checks, security/privacy review, monitoring, and human approval of operational decisions.
