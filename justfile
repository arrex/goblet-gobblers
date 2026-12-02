set dotenv-load


DEFAULT_AGENT := "random_agent"


dev:
    python3.11 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt


sync:
    .venv/bin/python -m pip install -r requirements.txt


validate:
    .venv/bin/python validate_submission.py agents/student_agent.py --static_only


freeze:
     .venv/bin/python -m pip freeze > requirements.txt


lint:
    .venv/bin/python -m ruff check --fix .
    .venv/bin/python -m ruff format .


play agent=DEFAULT_AGENT:
    .venv/bin/python simulator.py --player_1 human_agent --player_2 {{agent}} --display


simulate agent=DEFAULT_AGENT:
    .venv/bin/python simulator.py --player_1 student_agent --player_2 {{agent}}


display agent=DEFAULT_AGENT:
    .venv/bin/python simulator.py --player_1 student_agent --player_2 {{agent}} --display


# strict autoplay only allowed on specific machines
autoplay strict="false" agent=DEFAULT_AGENT:
    .venv/bin/python simulator.py --player_1 student_agent --player_2 {{agent}} --autoplay \
    {{ if strict == "true" { "--strict" } else { "" } }}


backtest workers="4" seeds="12" strict="false":
    .venv/bin/python tuning/round_robin.py --backtest --dir backtest --workers {{quote(workers)}} --seeds {{quote(seeds)}} {{ if strict == "true" { "--strict" } else { "" } }}


profile limit="25" output="":
    .venv/bin/python scripts/profiler.py --limit {{quote(limit)}} {{ if output == "" { "" } else { "--output " + quote(output) } }}


bench-eval agent="student_agent":
    .venv/bin/python scripts/benchmark_eval.py --agent {{quote(agent)}}


bench-cache agent="student_agent" steps="12":
    .venv/bin/python scripts/benchmark_cache.py --agent {{quote(agent)}} --steps {{quote(steps)}}


rr workers="4" seeds="12" strict="false":
    .venv/bin/python tuning/round_robin.py --workers {{quote(workers)}} --seeds {{quote(seeds)}} {{ if strict == "true" { "--strict" } else { "" } }}


tune-weights mode="search" run="results/weights" hours="8" workers="4" validation_workers="2":
    .venv/bin/python -u scripts/tune_weights.py --run {{quote(run)}} --mode {{quote(mode)}} --hours {{quote(hours)}} --workers {{quote(workers)}} --validation-workers {{quote(validation_workers)}}
