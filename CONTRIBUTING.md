# Contributing

Contributions are welcome! Submit a pull request if you have improvements or new features to add. Make sure your changes pass all existing tests before submitting.
For larger code changes, please create an issue first.

We are still looking for more annotated snippets that will increase the quality of Log Detective's results. You can contribute on our [website](https://logdetective.com/).

Use pre-commit to ensure that your code meets basic linting requirements.

## Prerequisites

- Environment variables are in `env_file`; server config is in `server/config.yml`.
- For deployment guidelines refer to [Server section](./README.md#server) in `README.md`
- Local model requires a Jinja2 chat template at `./models/chat_template.jinja` for tool-call support.
- When deployed with a remote model, set credentials under `inference.provider_settings` in `server/config.yml`.

## Setup

- Requires Python >=3.11,<3.14.
- Dependencies managed by Poetry (defined in `pyproject.toml`).
- Tests orchestrated by Tox (`base_python = 3.13`).

To install full superset of dependencies in a single resolution pass, use:
`poetry install --extras "testing"`

Dev stack uses `containers/docker-compose-dev.yaml` which extends the base `containers/docker-compose.yaml`.
On a new database, the one-shot `migrate` service installs Procrastinate's pinned schema and then runs Alembic before API and worker services start. Procrastinate upgrades require its supplied SQL migrations; its 3.9 schema installer is not an idempotent upgrader.
The migration service installs the complete project wheel without dependencies in the minimal Fedora-based `containers/Containerfile.migrate`. Its runtime subset is declared in the standard `[dependency-groups].migration` group and installed at the versions recorded in `poetry.lock`.
For CUDA GPU acceleration, uncomment the device lines in `containers/docker-compose-dev.yaml`.

- `make dev-up` starts the dev stack (inference, server, analysis worker, maintenance worker, postgres, nginx)
- `make dev-down` tears down dev stack
- `make rebuild-server` and `make rebuild-postgres` rebuild server/postgres image without cache
- `make rebuild-migrate` rebuilds migrate image -- should be run before `make dev-up` in case of any changes/additions to alembic revisions.

## Testing

Tests must placed in the `./tests/` path.

Postgresql client utilities are required to run tests.
```sh
dnf install postgresql
```

The [tox](https://github.com/tox-dev/tox) is used to manage tests.

```sh
tox
```
Will create a virtual environment with dependencies and run all the tests. For more information follow the tox help.

To run only tests:

```sh
tox run -e pytest
```

Execution of tests with `tox -e pytest` - requires podman.
Container `postgresql-test` with Postgres + pgvector (see `containers/Containerfile.database`),
with bind to host port `5432` is used as database backend for testing.

- Async tests use `@pytest.mark.asyncio` decorator
- Mocking: `unittest.mock` for object mocking/patching, `aiointercept` for async HTTP
- Base test fixtures live in `tests/test_helpers.py`
- Test module names must follow names of modules containing tested code with a `test_` prefix
- Tests should pass without warning if at all possible
- Tests must not take excessivelly long time
- Tests must not pollute the working directory
- Tests should not introduce new dependencies, unless absolutely justified
- Tests should not be skipped during test suite execution, unless justified
- Tests must have descriptive names and documentation in form of docstrings or comments

### CI

- CI uses GitHub workflows in `.github/`
- Workflows must use minimal permissions needed to accomplish their task
- All github actions used must be pinned to upstream hash, not the release tag
- Version of the action used must follow action reference. For example `actions/some_action@HASH # v1.0.0`
- `.github/workflows/pytest.yml` uses `pytest` tox environment
- `.github/workflows/tox-lint.yml` uses `lint`, `ruff`, `style` and `djlint` tox environments
- All tests must be executable both locally and in CI

## Linting

Project employes linters to maintain code style and general quality.
Ensure that your code passes all linter environments managed by tox,
and linters executed by pre-commit.

Modification of linter behavior, must be consulted with maintainers.

### Pre-commit

- Pre-commit hooks are configured in `.pre-commit-config.yaml`
- All pre-commit hook repos used must be pinned to upstream hash, not the release tag
- Update pre-commit repo references using `pre-commit autoupdate --freeze` when possible
- Version of the pre-commit repo used must follow repo reference.
  For example `rev: <HASH>  # frozen: 1.0.0`
- all pre-commit tests must pass before a commit is made

## VS Code testing with podman/docker-compose

- In `containers/Containerfile`, add `debugpy` as a dependency

```diff
+RUN pip3 install debugpy
```

- Rebuild server image with new dependencies

```sh
make rebuild-server
```

- Forward debugging port in `containers/docker-compose.yaml` for `server` service.

```diff
     ports:
       - "${LOGDETECTIVE_SERVER_PORT:-8080}:${LOGDETECTIVE_SERVER_PORT:-8080}"
+      - "${VSCODE_DEBUG_PORT:-5678}:${VSCODE_DEBUG_PORT:-5678}"
```

- Add `debugpy` code in a logdetective file where you want to stop at first.

```diff
+import debugpy
+debugpy.listen(("0.0.0.0", 5678))
+debugpy.wait_for_client()
```

- Prepare `.vscode/launch.json` configuration for Visual Studio Code (at least the following configuration is needed)

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Python Debugger: Remote Attach",
      "type": "debugpy",
      "request": "attach",
      "connect": {
        "host": "localhost",
        "port": 5678
      },
      "pathMappings": [
        {
          "localRoot": "${workspaceFolder}",
          "remoteRoot": "/src"
        }
      ]
    }
  ]
}
```

- Run the server

```sh
cd containers
podman-compose --project-name logdetective -f docker-compose-dev.yaml up server
```

- Run Visual Stdio Code debug configuration named *Python Debug: Remote Attach*

## Code

### Package layout

- `logdetective/` - FastAPI app, Procrastinate worker/tasks, config, routes, GitLab/Koji integrations, extractors, prompt management, utilities
- `logdetective/prompts/` - Prompt templates for agents
- `logdetective/agents/` - independent build and Testing Farm workflows, with shared extractor setup and tool definitions
- `logdetective/database/` - SQLAlchemy async engine, session factory, transaction helpers
- `logdetective/database/models/` - ORM models (metrics, merge requests, koji, annotated builds with pgvector)
- `logdetective/templates/` - Jinja2 response templates (HTML, GitLab markdown)
- `alembic/versions/` - Database migration scripts
- `server/` - Deployment configs (gunicorn, nginx templates, server config YAML)
- `containers/` - Containerfiles, docker/podman compose files for local and prod deployment
- `docs/` - User-facing documentation, including guides and examples
- `tests/` - Tests (requires PostgreSQL)

### Logs

Log statements must be used to inform about application behavior during runtime.
Start and finish of long running operations must be logged.

All log messages produced by server must use centralized logging facility,
`logdetective.config.LOG` if at all possible. Modules that can not import it,
must use `logging.getLogger("logdetective")` instead.
Log messages must use appropriate levels. When logging errors, use `exc_info`
to provide additional information about the issue, when exception contents
are safe to log.

Log messages must not contain credentials, or other sensitive data.

### Docstrings

All functions, classes and their methods of non-trivial complexity must have docstrings.
Usage of docstrings for modules is encouraged.

Docstring should not employ overly verbose prose. Detailed description
of application behavior belongs in documentation.

Docstrings must use [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings).

## Documentation

When making changes, verify if docs need updating:

- [AGENTS.md](./AGENTS.md)
- [CONTRIBUTING.md](./CONTRIBUTING.md) - general contributor guidelines
- [PUBLISHING](./PUBLISHING) - method for producing new release
- [THREAT_MODEL.md](./THREAT_MODEL.md) - security assets, entry points, threats
- [README.md](./README.md) - general usage, installation, configuration overview
- [docs/agents.md](./docs/agents.md) - purpose, configuration and general behavior of agents
- [docs/api.md](./docs/api.md) - API requests, task lifecycle, authentication, metrics, and examples
- [docs/database.md](./docs/database.md) - database schema management, table ownership, relationship to Procrastinate workers
- [docs/tools.md](./docs/tools.md) - tools available to agents, their behavior, configuration and dependencies
- [docs/workers.md](./docs/workers.md) - behavior of Procrastinate workers, states and time management
- [alembic/er_diagram.md](./alembic/er_diagram.md) - Mermaid ER diagram; regenerate with `make generate-db-diagram` after schema changes (alembic revisions)

## Commit format

All commits must use an accurate `Signed-off-by` trailer.
If a commit was made with help of an AI agent, an accurate `Assisted-by`
trailer must be used. The trailer must contain name of the harness used.
Optionally, it may contain name of the model.
