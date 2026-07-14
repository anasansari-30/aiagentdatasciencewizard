# LangGraph Data Science Agent

An agent that inspects, analyzes, and evaluates CSV datasets on request — built with LangGraph and Groq. Ask it what data is available, what a dataset's columns look like, or to train and evaluate a model, and it reasons through custom tools to answer.

## What it does

Ask it something like:

> "Give me the names of datasets available"
> "Column names?"
> "Run the classification and regression models on both"

The agent inspects your local `.csv` files, summarizes their structure, decides whether a dataset looks suited for classification or regression (based on its target column's data type), and can train and evaluate a real scikit-learn model on request — all through natural conversation, with an interactive chat loop.

## Tools

- **`list_csv_files`** — scans the working directory and returns available CSV filenames
- **`preload_datasets`** — loads CSVs into a shared in-memory cache (`DATAFRAME_CACHE`) so they're read from disk only once
- **`get_dataset_summaries`** — returns column names and data types for one or more cached datasets
- **`call_dataframe_method`** — dynamically calls any no-argument pandas DataFrame method (`head`, `describe`, `info`, etc.) by name, using `getattr` + `callable` checks
- **`evaluate_classification_dataset`** — trains a `RandomForestClassifier` and returns accuracy
- **`evaluate_regression_dataset`** — trains a `RandomForestRegressor` and returns R² and Mean Squared Error

## Skills demonstrated

- Global in-memory caching (`DATAFRAME_CACHE`) to avoid re-reading files and re-describing data on every LLM turn — saving tokens and improving performance
- Dynamic method dispatch with `getattr(df, method, None)` + `callable()`, letting one tool safely expose many pandas operations without a separate function for each
- Migrating an agent from the older `initialize_agent` / `create_openai_tools_agent` + `AgentExecutor` pattern to LangGraph's `create_react_agent` — including debugging the `ChatPromptTemplate` vs. plain-string prompt mismatch, and the `{"input": ...}` vs. `{"messages": [...]}` calling-convention difference between the two frameworks
- Iterative system-prompt design: an initial prompt that only asked the agent to classify each dataset caused it to shoehorn evaluation metrics into unrelated questions; broadening the prompt to describe all available tools and instructing the agent to answer only what was asked fixed this
- Real error handling patterns across tools: per-item `try/except` inside loops (so one bad file doesn't sink an entire batch), defensive cache-checks so tools work regardless of call order, and consistent error-dict return shapes matching each tool's type hint
- An interactive `while True` chat loop for querying the agent conversationally, with case-insensitive exit handling
- Environment and secrets hygiene (`.env`, `.gitignore`) kept consistent across multiple portfolio projects

## Setup

```bash
git clone https://github.com/anasansari-30/langgraph-data-science-agent.git
cd langgraph-data-science-agent
conda create -n aiagent python=3.11
conda activate aiagent
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

Get a free key at [console.groq.com](https://console.groq.com).

Then launch:

```bash
jupyter notebook
```

and open `dataanalyticsagent.ipynb`.

## Example trace

```
You: give me the names of dataset available
Agent: The available datasets are:
- classification_dataset.csv
- regression_dataset.csv

You: column names?
Agent: [lists all 31 columns of the classification dataset and all 10 columns
        of the regression dataset]

You: run the classification and regression models on both
Agent: The classification dataset has an accuracy of 0.9649, while the
       regression dataset has an R2 score of 0.8185 and a mean squared
       error of 0.2377.
```

Under the hood, this runs a real multi-step tool chain: `list_csv_files` →
`get_dataset_summaries` → `evaluate_classification_dataset` +
`evaluate_regression_dataset` (called in parallel) → a synthesized final answer.

## What I'd improve

- `call_dataframe_method` only supports no-argument methods — extending it to
  accept method arguments (e.g. `df.head(10)`) would make it more useful.
- The classification/regression evaluators duplicate cache-loading and
  error-handling logic; this could be extracted into a shared internal helper.
- No retry logic for transient tool failures (e.g. a corrupted CSV) — a
  bounded retry, similar to a standard backoff pattern, would make the agent
  more resilient in a longer-running session.

## Stack

Python · LangGraph · LangChain · Groq · pandas · scikit-learn · Jupyter
"# aiagentdatasciencewizard" 
