import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

GREEN, RED, GREY, YELLOW = "#1F5C4A", "#B4482F", "#C5D1CC", "#F2C94C"
LABELS = {"GrLivArea": "Living area", "OverallQual": "Quality", "TotalBsmtSF": "Basement",
          "YearBuilt": "Year built", "BedroomAbvGr": "Bedrooms", "FullBath": "Bathrooms",
          "GarageCars": "Garage", "LotArea": "Land size", "Neighborhood": "Neighborhood",
          "HouseStyle": "House style"}
STYLES = {"1Story": "One storey", "2Story": "Two storey", "1.5Fin": "1½ storey, finished",
          "1.5Unf": "1½ storey, unfinished", "2.5Fin": "2½ storey, finished",
          "2.5Unf": "2½ storey, unfinished", "SFoyer": "Split foyer", "SLvl": "Split level"}


@st.cache_resource
def load_model():
    return joblib.load("models/house_model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv("data/raw_housing.csv")


bundle, df = load_model(), load_data()
pipe = bundle["pipeline"]
columns = bundle["numeric"] + bundle["categorical"]

st.markdown(f"""<style>
.price {{background:{GREEN}; color:#fff; padding:1.6rem 1.8rem; border-radius:14px;
         border-bottom:10px solid {YELLOW};}}
.price p {{margin:0; color:#fff;}}
.price .big {{font-family:'Bricolage Grotesque',sans-serif; font-weight:800;
              font-size:clamp(2.6rem,6vw,4.2rem); line-height:1.1;}}
</style>""", unsafe_allow_html=True)

st.title("What is this house worth?")
st.write("Estimates based on home sales in Ames, Iowa (USA), 2006–2010, in US dollars.")

tab1, tab2, tab3 = st.tabs(["Estimate", "Neighborhoods", "Model accuracy"])

with tab1:
    form, result = st.columns([5, 6], gap="large")
    with form:
        with st.container(border=True):
            st.subheader("The house")
            a, b = st.columns(2)
            area = a.number_input("Living area (sq ft)", 300, 6000, 1500, 50)
            lot = b.number_input("Land size (sq ft)", 1000, 200000, 9500, 500)
            basement = a.number_input("Basement (sq ft)", 0, 6000, 900, 50)
            year = b.number_input("Year built", 1870, 2010, 1980)
            style = a.selectbox("House style", sorted(df["HouseStyle"].unique()),
                                format_func=lambda s: STYLES.get(s, s))
            hood = b.selectbox("Neighborhood", sorted(df["Neighborhood"].unique()))
            quality = st.slider("Overall quality (1 poor, 10 excellent)", 1, 10, 6)
            beds = st.slider("Bedrooms", 0, 8, 3)
            baths = st.slider("Full bathrooms", 0, 3, 2)
            cars = st.slider("Garage spaces", 0, 4, 2)

    row = pd.DataFrame([{"GrLivArea": area, "OverallQual": quality, "TotalBsmtSF": basement,
                         "YearBuilt": year, "BedroomAbvGr": beds, "FullBath": baths,
                         "GarageCars": cars, "LotArea": lot, "Neighborhood": hood,
                         "HouseStyle": style}])
    log_price = pipe.predict(row)[0]
    price = np.exp(log_price)
    low, high = np.exp(log_price + bundle["low"]), np.exp(log_price + bundle["high"])

    with result:
        st.markdown(f"""<div class="price"><p>Estimated price</p>
        <p class="big">${price:,.0f}</p>
        <p>Likely between ${low:,.0f} and ${high:,.0f}</p></div>""", unsafe_allow_html=True)

        typical = df.loc[df["Neighborhood"] == hood, "SalePrice"].median()
        gap = (price / typical - 1) * 100
        st.write(f"That is **{abs(gap):.0f}% {'above' if gap >= 0 else 'below'}** "
                 f"the middle sale price in {hood} (${typical:,.0f}).")

        prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
        dense = lambda m: m.toarray() if hasattr(m, "toarray") else m
        effect = model.coef_ * (dense(prep.transform(row))[0]
                                - dense(prep.transform(df[columns])).mean(axis=0))
        names = [n.split("__")[1].split("_")[0] for n in prep.get_feature_names_out()]
        why = pd.Series(effect, index=names).groupby(level=0).sum()
        why = pd.DataFrame({"Feature": [LABELS[n] for n in why.index],
                            "Effect": np.expm1(why.values)})
        st.subheader("What moves the price")
        st.altair_chart(alt.Chart(why).mark_bar().encode(
            x=alt.X("Effect:Q", axis=alt.Axis(format="+%"), title="Compared with an average house"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            color=alt.condition("datum.Effect > 0", alt.value(GREEN), alt.value(RED)),
            tooltip=["Feature", alt.Tooltip("Effect:Q", format="+.1%")],
        ), width="stretch")

        history = st.session_state.setdefault("history", [])
        save, download = st.columns(2)
        if save.button("Save to compare", type="primary", width="stretch"):
            history.append({"Neighborhood": hood, "Area": area, "Quality": quality,
                            "Year": year, "Price": f"${price:,.0f}"})
        download.download_button("Download report",
                                 row.assign(EstimatedPrice=round(price)).to_csv(index=False),
                                 "prediction.csv", width="stretch")
        if history:
            st.dataframe(pd.DataFrame(history), hide_index=True, width="stretch")

with tab2:
    st.subheader(f"Middle sale price by neighborhood ({hood} highlighted)")
    areas = df.groupby("Neighborhood", as_index=False)["SalePrice"].median()
    st.altair_chart(alt.Chart(areas).mark_bar().encode(
        x=alt.X("SalePrice:Q", axis=alt.Axis(format="$,.0f"), title=None),
        y=alt.Y("Neighborhood:N", sort="-x", title=None),
        color=alt.condition(alt.datum.Neighborhood == hood, alt.value(GREEN), alt.value(GREY)),
        tooltip=["Neighborhood", alt.Tooltip("SalePrice:Q", format="$,.0f")],
    ).properties(height=560), width="stretch")

with tab3:
    st.dataframe(bundle["results"].round(3), hide_index=True, width="stretch")
    st.write("R2 closer to 1 is better. MAE and RMSE are average errors in dollars, so lower is better. "
             "This app uses Linear Regression.")