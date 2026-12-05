from prometheus_client import Counter, Gauge, Histogram

# Counts every prediction, split by the predicted class.
PREDICTIONS = Counter(
    "sentiment_predictions_total",
    "Number of predictions made",
    ["label"],
)

# Counts failed /predict calls.
PREDICT_ERRORS = Counter(
    "sentiment_predict_errors_total",
    "Number of /predict requests that raised an error",
)

# How long a prediction takes. Buckets cover your Locust range:
# ~20 ms (fast) up to 30 s (1000-user overload).
PREDICT_LATENCY = Histogram(
    "sentiment_predict_latency_seconds",
    "Time spent running a prediction",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)

# Requests being processed right now (goes up and down).
IN_PROGRESS = Gauge(
    "sentiment_predict_in_progress",
    "Number of /predict requests currently being processed",
)
