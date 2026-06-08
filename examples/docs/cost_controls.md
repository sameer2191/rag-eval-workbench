# Cost Controls

The offline workbench uses only the Python standard library for the runnable core. The demo does not call external services, does not require paid API keys, and does not send documents to a hosted model.

Estimated cost is tracked as a metric so the same benchmark shape can be reused with real model providers later. In the default local run, estimated_cost_usd is zero because retrieval, synthesis, judging, and dashboard generation all run locally.

Optional production integrations can add FastAPI for serving, Streamlit for analyst workflows, LangChain for provider adapters, and MLflow for experiment tracking. Those integrations should remain optional so tests and demos continue to run offline.
