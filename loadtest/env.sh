# Environment for every load-test process. Source it, don't run it.
#
#     source loadtest/env.sh
#
# The API key is junk on purpose. If OPENROUTER_BASE_URL ever fails to take
# effect, the first request goes to the real OpenRouter with real money behind
# it — 100 parallel conversations before anyone notices. A junk key turns that
# misconfiguration into an immediate 401 instead of a bill.

export DJANGO_SETTINGS_MODULE=config.settings
export POSTGRES_HOST="${POSTGRES_HOST:-localhost}"
export POSTGRES_PORT="${POSTGRES_PORT:-5432}"

export OPENROUTER_BASE_URL="${OPENROUTER_BASE_URL:-http://127.0.0.1:8100/v1}"
export OPENROUTER_API_KEY="mock-key-do-not-bill"

# Latency the mock holds each call for, matching the real profile documented in
# engine/turn.py. This is the window the application spends waiting, which is
# the whole subject of the experiment.
export MOCK_REPLY_DELAY="${MOCK_REPLY_DELAY:-1.0}"
export MOCK_EXTRACTION_DELAY="${MOCK_EXTRACTION_DELAY:-4.0}"
export MOCK_EMBEDDING_DELAY="${MOCK_EMBEDDING_DELAY:-0.15}"

# The two changes under test. Both default off, so the baseline is the shipped
# behaviour and each run is a config flip rather than a code edit.
export DB_POOL_MAX_SIZE="${DB_POOL_MAX_SIZE:-0}"
export DB_RELEASE_DURING_LLM="${DB_RELEASE_DURING_LLM:-false}"
