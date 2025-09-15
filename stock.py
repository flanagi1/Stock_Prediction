import streamlit as st
import yfinance as yf
import pandas as pd
import requests
from bs4 import BeautifulSoup
from io import StringIO
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
import datetime as dt

st.title("Stock Analysis Dashboard")

stock_dict = {
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Google": "GOOGL",
    "Amazon": "AMZN",
    "Tesla": "TSLA"
}

selected_name = st.selectbox("Select a stock:", list(stock_dict.keys()))
selected_stock = stock_dict[selected_name]

st.write(f"**You selected:** {selected_name} ({selected_stock})")

period_options = ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"]
selected_period = st.selectbox("Select historical period:", period_options, index=5)  # default = "5y"

st.write(f"Showing {selected_period} of data")

def fetch_stock_data(ticker, period):
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)
    return hist

def fetch_financials(ticker):
    stock = yf.Ticker(ticker)
    quarterly = stock.quarterly_financials
    annual = stock.financials
    return quarterly, annual

stock_data = fetch_stock_data(selected_stock, selected_period)
quarterly_fin, annual_fin = fetch_financials(selected_stock)

st.subheader(f"{selected_name} Stock Price ({selected_period})")

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(stock_data.index, stock_data['Close'], label="Close Price", color="blue")

# Add labels & title
ax.set_title(f"{selected_name} Stock Price over {selected_period}", fontsize=14)
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Stock Price ($)", fontsize=12)
ax.legend()

st.pyplot(fig)

st.subheader(f"{selected_name} Quarterly Total Revenue")
if "Total Revenue" in quarterly_fin.index:
    st.write(quarterly_fin.loc["Total Revenue"])
else:
    st.write("No quarterly revenue data available")

st.subheader(f"{selected_name} Annual Total Revenue")
if "Total Revenue" in annual_fin.index:
    st.write(annual_fin.loc["Total Revenue"])
else:
    st.write("No annual revenue data available")


def fetch_macrotrends_revenue(ticker):
    url = f"https://www.macrotrends.net/stocks/charts/{ticker}/{ticker.lower()}/revenue"
    html_data = requests.get(url).text
    soup = BeautifulSoup(html_data, "html.parser")
    tables = soup.find_all("table")
    
    if len(tables) > 0:
        revenue_df = pd.read_html(StringIO(str(tables[0])))[0]
        revenue_df.columns = ["Date", "Revenue"]
        revenue_df["Revenue"] = revenue_df["Revenue"].str.replace(",", "").str.replace("$", "")
        revenue_df = revenue_df[revenue_df["Revenue"] != ""]
        return revenue_df
    else:
        return pd.DataFrame(columns=["Date", "Revenue"])

revenue_df = fetch_macrotrends_revenue(selected_stock)

st.subheader(f"{selected_name} Historical Revenue (from Macrotrends)")
if not revenue_df.empty:
    st.dataframe(revenue_df.tail())
else:
    st.write("No revenue data found on Macrotrends")

st.subheader("Stock Price Prediction")


forecast_years = st.selectbox("Predict stock price in:", [1, 2, 5, 10])
days_ahead = forecast_years * 365 


df = stock_data.reset_index()
df["Date"] = pd.to_datetime(df["Date"])


lookback_years = int(forecast_years * 2.2)
start_date = df["Date"].max() - pd.DateOffset(years=lookback_years)

df = df[df["Date"] >= start_date].copy()

df["Days"] = (df["Date"] - df["Date"].min()).dt.days

X = np.array(df["Days"]).reshape(-1, 1)   
y = df["Close"].values                    

model = LinearRegression()
model.fit(X, y)

future_day = df["Days"].max() + days_ahead
future_date = df["Date"].max() + pd.DateOffset(days=days_ahead)
predicted_price = model.predict([[future_day]])[0]

st.write(f"📈 Predicted {selected_name} stock price in {forecast_years} years ({future_date.date()}): **${predicted_price:.2f}**")

all_days = np.arange(0, future_day + 1)
all_dates = [df["Date"].min() + pd.Timedelta(days=int(x)) for x in all_days]
trendline = model.predict(all_days.reshape(-1, 1))


fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(df["Date"], df["Close"], label="Historical Close Price", color="blue")

# regression line over full history
ax.plot(df["Date"], model.predict(X), label="Trendline", color="orange")

# future prediction point
ax.scatter(future_date, predicted_price, color="red", s=100, label=f"Predicted ({forecast_years}y)")

ax.set_title(f"{selected_name} Stock Price Prediction ({forecast_years} years ahead)", fontsize=14)
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Stock Price ($)", fontsize=12)
ax.legend()

st.pyplot(fig)