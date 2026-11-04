dev:
    python3.11 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt

sync:
    .venv/bin/python -m pip install -r requirements.txt

freeze:
     .venv/bin/python -m pip freeze > requirements.txt

lint:
    .venv/bin/python -m ruff check --fix .
    .venv/bin/python -m ruff format .
