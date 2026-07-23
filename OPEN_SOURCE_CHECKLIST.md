# Open Source Checklist

- [x] `.env` has been removed from the project directory.
- [x] `.env.example` is kept as the configuration template.
- [x] `.gitignore` excludes `.env`, data, logs, cache files and generated databases.
- [x] `environment.yml` and Dockerfile are provided for isolated runtime setup.
- [x] README is rewritten as a GitHub-facing Agent project README.
- [x] CI workflow runs compile, retrieval eval and pipeline eval.
- [x] Offline eval does not require LLM or private keys.
- [x] Knowledge files are project examples, not real user conversations.
