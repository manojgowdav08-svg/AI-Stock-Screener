from scipy.optimize import minimize
from flask import Flask, render_template, request, redirect, url_for, session,jsonify,Response
from pymongo import MongoClient
import yfinance as yf
from sklearn.linear_model import LinearRegression
import numpy as np
from flask_mail import Mail, Message
import pandas as pd 
from statsmodels.tsa.arima.model import ARIMA
from scipy.stats import zscore
import requests
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import base64
import io
import cohere
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)
app.secret_key = "change_this_secret"  # For session management

app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USERNAME'] = 'ADMIN_EMAIL@gmail.com'      # <-- Admin email
app.config['MAIL_PASSWORD'] = 'APP_PASSWORD'               # <-- App password
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USE_SSL'] = False
mail = Mail(app)

ALERT_THRESHOLD = 100  # Example: send alert if price drops below this (customizable)

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
co = cohere.Client(COHERE_API_KEY)


def send_alert_email(to_email, ticker, threshold, last_price):
    msg = Message(
        subject=f"Stock Price Alert: {ticker}",
        sender=app.config['MAIL_USERNAME'],
        recipients=[to_email]
    )
    msg.body = (f"Hi,\n\nYour smart alert for {ticker} has been triggered!\n"
                f"Current price: ${round(last_price,2)} is below your set threshold of ${threshold}.\n\n"
                "Log in to your dashboard for more details.")
    mail.send(msg)



# MongoDB configuration
MONGO_URI = os.getenv("MONGO_URI")
client = MongoClient(MONGO_URI)
db = client['ai_stock_screener_db']
users_collection = db['users']

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == "POST":
        email = request.form.get('email')
        pw = request.form.get('password')
        user = users_collection.find_one({'email': email})
        if not user or user['password'] != pw:
            error = "Invalid email or password."
        else:
            session['username'] = user.get('username', '')  # Store username in session
            return redirect(url_for('dashboard'))
    return render_template('login.html', error=error)

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    error = None
    if request.method == "POST":
        username = request.form.get('username')
        email = request.form.get('email')
        pw = request.form.get('password')
        cpw = request.form.get('confirm_password')
        if users_collection.find_one({'email': email}):
            error = "Email already registered."
        elif pw != cpw:
            error = "Passwords do not match."
        elif len(pw) < 6:
            error = "Password must be at least 6 characters."
        elif len(username) < 2:
            error = "Username must be at least 2 characters."
        else:
            users_collection.insert_one({'username': username, 'email': email, 'password': pw})
            return redirect(url_for('login'))
    return render_template('signup.html', error=error)

@app.route('/dashboard')
def dashboard():
    username = session.get('username', 'Investor')
    return render_template('dashboard.html', username=username)


nltk.download('vader_lexicon')
MARKETAUX_API_KEY = 'hOaBPddzVKjHv0sr4rJoZKLRfgGEs6BwIwMcglW9'

@app.route('/sentiment-analysis', methods=['GET', 'POST'])
def sentiment_analysis():
    result = error = None
    if request.method == "POST":
        ticker = request.form.get('ticker', '').upper().strip()
        try:
            url = f"https://api.marketaux.com/v1/news/all?symbols={ticker}&filter_entities=true&language=en&limit=7&api_token={MARKETAUX_API_KEY}"
            resp = requests.get(url)
            if resp.status_code != 200:
                raise Exception("News API error")
            data = resp.json()
            articles = data.get('data', [])
            headlines = [a.get('title') for a in articles if 'title' in a][:7]
            if not headlines:
                error = "No news headlines found for this ticker."
            else:
                sid = SentimentIntensityAnalyzer()
                scores = [sid.polarity_scores(h) for h in headlines]
                avg_scores = {
                    'pos': round(sum(s['pos'] for s in scores)/len(scores), 2),
                    'neg': round(sum(s['neg'] for s in scores)/len(scores), 2),
                    'neu': round(sum(s['neu'] for s in scores)/len(scores), 2),
                    'compound': round(sum(s['compound'] for s in scores)/len(scores), 2)
                }
                label = (
                    "Positive" if avg_scores['compound'] > 0.1 else
                    "Negative" if avg_scores['compound'] < -0.1 else
                    "Neutral"
                )
                result = {**avg_scores, 'label': label, 'headlines': headlines}
        except Exception as ex:
            error = "Error: " + str(ex)
    return render_template('sentiment_analysis.html', result=result, error=error)

@app.route('/stock-trend-prediction', methods=['GET', 'POST'])
def stock_trend_prediction():
    result = error = None
    chart_data = None
    if request.method == "POST":
        ticker = request.form.get('ticker', '').upper().strip()
        try:
            # Download recent daily close prices, last 180 days
            df = yf.download(ticker, period="180d", interval="1d")
            if df.empty or 'Close' not in df.columns:
                error = "No price data found for this ticker."
            else:
                closing_prices = df['Close'].dropna().values
                if len(closing_prices) < 30:
                    error = "Not enough price data for prediction."
                else:
                    # Forecast next 7 days using simple linear regression
                    X = np.arange(len(closing_prices)).reshape(-1, 1)
                    y = closing_prices
                    model = LinearRegression()
                    model.fit(X, y)
                    future_X = np.arange(len(closing_prices), len(closing_prices) + 7).reshape(-1, 1)
                    future_prices = model.predict(future_X)
                    # Convert arrays to lists of floats
                    actual_prices = [float(x) for x in closing_prices[-30:]]
                    predicted_prices = [float(p) for p in future_prices]
                    trend_prices = actual_prices + predicted_prices
                    dates = [d.strftime("%d-%b") for d in df.index[-30:]] + [f"Day+{i+1}" for i in range(7)]
                    chart_data = {
                        'labels': dates,
                        'prices': trend_prices,
                        'actual_prices': actual_prices
                    }
                    result = {
                        'ticker': ticker,
                        'last_price': round(float(closing_prices[-1]), 2),
                        'future_prices': [round(float(p), 2) for p in predicted_prices]
                    }
        except Exception as ex:
            error = f"Error: {ex}"
    return render_template('stock_trend_prediction.html', result=result, chart_data=chart_data, error=error)

@app.route('/anomaly-detection', methods=['GET', 'POST'])
def anomaly_detection():
    result = error = None
    chart_data = None
    if request.method == "POST":
        ticker = request.form.get('ticker', '').upper().strip()
        try:
            df = yf.download(ticker, period="180d", interval="1d")
            # Robust Data Checks
            if df.empty:
                error = "No price data found for this ticker."
            elif 'Close' not in df.columns:
                error = "No price data found for this ticker."
            elif df['Close'].dropna().empty:
                error = "No price data found for this ticker."
            else:
                closes = df['Close'].dropna().astype(float)
                if len(closes) < 30:
                    error = "Not enough data to check for anomalies."
                else:
                    closes_array = closes.values
                    zscores = zscore(closes_array)
                    # Find indices of anomalies (Z-score > 2.0)
                    anomalies_idx = np.where(np.abs(zscores) > 2.0)[0]
                    anomaly_dates = [str(closes.index[i].date()) for i in anomalies_idx]
                    anomaly_prices = [float(closes.iloc[i]) for i in anomalies_idx]

                    # Chart data for plotting
                    prices = closes_array.tolist()
                    labels = [d.strftime("%d-%b") for d in closes.index]
                    is_anomaly = ["yes" if i in anomalies_idx else "no" for i in range(len(closes_array))]

                    chart_data = {
                        'labels': labels,
                        'prices': prices,
                        'anomalies': anomaly_prices,
                        'anomaly_flags': is_anomaly,
                    }
                    result = {
                        'ticker': ticker,
                        'count': len(anomalies_idx),
                        'anomaly_points': list(zip(anomaly_dates, [round(x,2) for x in anomaly_prices]))
                    }
        except Exception as ex:
            error = f"Error: {ex}"
    return render_template('anomaly_detection.html', result=result, chart_data=chart_data, error=error)


@app.route('/alerts', methods=['GET', 'POST'])
def alerts():
    alert_status = ""
    result = error = None
    if not session.get('username'):
        return redirect(url_for('login'))
    user_email = session.get('user_email')
    username = session.get('username')
    if request.method == "POST":
        ticker = request.form.get('ticker', '').upper().strip()
        try:
            threshold_str = request.form.get('threshold', '').strip()
            threshold = float(threshold_str)
        except Exception:
            error = "Please enter a valid number for your threshold."
            return render_template('alerts.html', result=result, error=error, alert_status=alert_status)
        try:
            df = yf.download(ticker, period="7d", interval="1d")
            if df.empty or 'Close' not in df.columns or df['Close'].dropna().empty:
                error = "No price data found for this ticker."
            else:
                last_price = float(df['Close'].dropna().iloc[-1])
                # Store the threshold in MongoDB for the current user and ticker
                users_collection.update_one(
                    {"username": username},
                    {"$set": {f"alerts.{ticker}": threshold}}
                )
                if last_price < threshold:
                    send_alert_email(user_email, ticker, threshold, last_price)
                    alert_status = f"Alert triggered! Email sent to {user_email}."
                else:
                    alert_status = f"No alert: {ticker} is above your threshold (${threshold})."
                result = {
                    'ticker': ticker,
                    'last_price': round(last_price, 2),
                    'threshold': threshold
                }
        except Exception as ex:
            error = f"Error: {ex}"
    return render_template('alerts.html', result=result, error=error, alert_status=alert_status)


@app.route('/portfolio', methods=['GET', 'POST'])
def portfolio():
    result = error = None
    chart_base64 = None
    allocations = []
    asset_stats = []
    corr_matrix = {}
    tickers = []
    rf = 0.02  # Default risk-free rate (2%)
    if request.method == "POST":
        # Get user tickers/input
        tickers = request.form.get('tickers', '').upper().replace(',', ' ').split()
        risk_free_rate = request.form.get('risk_free_rate', '').strip()
        try:
            rf = float(risk_free_rate) / 100 if risk_free_rate else 0.02
        except:
            rf = 0.02

        try:
            if len(tickers) < 2:
                error = "Please enter at least two tickers."
            else:
                data = yf.download(tickers, period="1y")['Close'].dropna()
                returns = np.log(data / data.shift(1)).dropna()
                mean_returns = returns.mean() * 252
                cov_matrix = returns.cov() * 252
                num_assets = len(tickers)

                def portfolio_performance(weights):
                    ret = np.dot(weights, mean_returns)
                    vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                    sharpe = (ret - rf) / vol if vol > 0 else 0
                    return ret, vol, sharpe

                def neg_sharpe_ratio(weights):
                    _, _, sharpe = portfolio_performance(weights)
                    return -sharpe

                constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
                bounds = tuple((0, 1) for _ in range(num_assets))
                init_guess = num_assets * [1. / num_assets]

                opt = minimize(neg_sharpe_ratio, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)

                if not opt.success:
                    error = "Optimization failed. Try different tickers."
                else:
                    opt_weights = opt.x
                    exp_ret, exp_vol, exp_sharpe = portfolio_performance(opt_weights)
                    allocations = [(tickers[i], round(100 * w, 2)) for i, w in enumerate(opt_weights)]
                    # Per-asset stats
                    asset_stats = []
                    for i, t in enumerate(tickers):
                        ann_ret = round(mean_returns[t] * 100, 2)
                        ann_vol = round(np.sqrt(cov_matrix.loc[t, t]) * 100, 2)
                        asset_stats.append((t, ann_ret, ann_vol))
                    # Correlation matrix
                    corr_matrix = returns.corr().round(2).to_dict()
                    # Monte Carlo simulation for scatter plot
                    sim_num = 5000
                    port_returns, port_vols = [], []
                    for _ in range(sim_num):
                        w = np.random.dirichlet(np.ones(num_assets), size=1)[0]
                        r, v, _ = portfolio_performance(w)
                        port_returns.append(r)
                        port_vols.append(v)
                    # Efficient frontier for plotting
                    frontier_x, frontier_y = [], []
                    target_returns = np.linspace(exp_ret * 0.5, exp_ret * 1.5, 80)
                    for ret_targ in target_returns:
                        constraints_rf = (
                            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                            {'type': 'eq', 'fun': lambda x: np.dot(x, mean_returns) - ret_targ}
                        )
                        result_rf = minimize(
                            lambda w: np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))),
                            init_guess, method='SLSQP', bounds=bounds, constraints=constraints_rf)
                        if result_rf.success:
                            frontier_x.append(result_rf.fun)
                            frontier_y.append(ret_targ)
                    # Generate efficient frontier chart
                    fig, ax = plt.subplots(figsize=(7.5, 5))
                    ax.scatter(port_vols, port_returns, c='#a5b4fc', alpha=0.5, s=10, label="Random Portfolios")
                    ax.plot(frontier_x, frontier_y, color="#2563eb", lw=2.3, label="Efficient Frontier")
                    ax.scatter(exp_vol, exp_ret, c="#f59e42", s=130, label="Optimal Portfolio", marker="*")
                    ax.set_xlabel('Annualized Volatility')
                    ax.set_ylabel('Annualized Expected Return')
                    ax.set_title('Portfolio Efficient Frontier')
                    ax.legend()
                    ax.grid(True, alpha=0.28)
                    plt.tight_layout()
                    buf = io.BytesIO()
                    plt.savefig(buf, format='png')
                    plt.close(fig)
                    chart_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                    result = {
                        "expected_return": round(exp_ret * 100, 2),
                        "expected_volatility": round(exp_vol * 100, 2),
                        "sharpe_ratio": round(exp_sharpe, 3),
                        "rf": round(rf * 100, 2)
                    }
        except Exception as ex:
            error = f"Error: {ex}"

    return render_template(
        "portfolio.html",
        result=result,
        allocations=allocations,
        chart_base64=chart_base64,
        asset_stats=asset_stats,
        tickers=tickers,
        corr_matrix=corr_matrix,
        error=error
    )

# Optional CSV Download route:
@app.route('/download-portfolio-report', methods=['POST'])
def download_portfolio_report():
    tickers = request.form.get('tickers', '')
    weights = request.form.get('weights', '')
    tickers_list = tickers.split(',')
    weights_list = weights.split(',')
    csv = "Ticker,Weight (%)\n" + "\n".join(f"{t},{w}" for t, w in zip(tickers_list, weights_list))
    return Response(csv, mimetype="text/csv", headers={"Content-disposition":"attachment; filename=portfolio.csv"})


@app.route('/chatbot', methods=['GET', 'POST'])
def chatbot():
    if 'chat_history' not in session:
        session['chat_history'] = []
    chat_history = session['chat_history']
    return render_template("chatbot.html", chat_history=chat_history)

@app.route('/ask', methods=['POST'])
def ask():
    user_message = request.json.get('message', '').strip()
    if not user_message:
        return jsonify({'answer': "Please enter a message.", "history": session['chat_history']})
    
    chat_history = session.get('chat_history', [])
    chat_history.append({"role": "user", "text": user_message})

    # Prepare conversation context
    context = "\n".join([
        ("User: " if m["role"] == "user" else "Bot: ") + m["text"]
        for m in chat_history[-8:]
    ])
    prompt = f"{context}\nBot:"

    try:
        # ✅ Updated to Cohere Chat API
        response = cohere_client.generate(
    model="command-r-plus-08-2024",  # or "command-r" (current stable)
    prompt="Write something...",


            temperature=0.6
        )
        bot_reply = response.text.strip()
    except Exception as ex:
        bot_reply = f"Sorry, an error occurred: {ex}"

    chat_history.append({"role": "bot", "text": bot_reply})
    session['chat_history'] = chat_history
    return jsonify({'answer': bot_reply, "history": chat_history})



@app.route('/')
def index():
    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)